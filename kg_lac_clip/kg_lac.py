from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from .clip_extractor import CLIPTokenOutput, OpenAICLIPTokenExtractor
from .config import KGLACConfig


@dataclass
class KGLACOutput:
    s_final: torch.Tensor
    s_global: torch.Tensor
    s_local: torch.Tensor
    gate: Optional[torch.Tensor]
    token_weights: torch.Tensor


class TextTokenWeightingHead(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, text_tokens: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        logits = self.scorer(text_tokens).squeeze(-1)
        logits = logits.masked_fill(~text_mask, -torch.finfo(logits.dtype).max)
        weights = torch.softmax(logits, dim=-1)
        weights = weights.masked_fill(~text_mask, 0.0)
        return weights


class LocalAlignmentHead(nn.Module):
    def __init__(self, dim: int, config: KGLACConfig):
        super().__init__()
        self.config = config
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.token_weighting = TextTokenWeightingHead(dim, config.token_hidden_dim)
        if config.use_gate:
            self.gate = nn.Sequential(
                nn.Linear(2, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )
        else:
            self.gate = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.eye_(self.q_proj.weight)
        nn.init.eye_(self.k_proj.weight)
        if self.gate is not None:
            last = self.gate[-1]
            nn.init.zeros_(last.weight)
            nn.init.constant_(last.bias, -4.0)

    def forward(
        self,
        image_global: torch.Tensor,
        text_global: torch.Tensor,
        image_patches: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> KGLACOutput:
        s_global = image_global @ text_global.t()
        token_weights = self.token_weighting(text_tokens, text_mask)
        s_local = self.pairwise_local_scores(image_patches, text_tokens, token_weights, text_mask)

        gate_value = None
        if self.gate is not None:
            gate_input = torch.stack([s_global, s_local], dim=-1)
            gate_value = torch.sigmoid(self.gate(gate_input).squeeze(-1))
            s_final = s_global + self.config.local_weight * gate_value * s_local
        else:
            s_final = s_global + self.config.local_weight * s_local

        return KGLACOutput(
            s_final=s_final,
            s_global=s_global,
            s_local=s_local,
            gate=gate_value,
            token_weights=token_weights,
        )

    def pairwise_local_scores(
        self,
        image_patches: torch.Tensor,
        text_tokens: torch.Tensor,
        token_weights: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        patches = F.normalize(self.k_proj(image_patches), dim=-1)
        tokens = F.normalize(self.q_proj(text_tokens), dim=-1)
        sim = torch.einsum("ind,tmd->itnm", patches, tokens)
        sim = sim.masked_fill(~text_mask[None, :, None, :], -torch.finfo(sim.dtype).max)

        if self.config.pooling == "max":
            token_local = sim.max(dim=2).values
        elif self.config.pooling == "softmax":
            attn = torch.softmax(sim / self.config.local_temperature, dim=2)
            token_local = (attn * sim).sum(dim=2)
        else:
            raise ValueError(f"Unsupported pooling: {self.config.pooling}")

        return (token_local * token_weights[None, :, :]).sum(dim=-1)


class KGLACModel(nn.Module):
    def __init__(self, clip_model: nn.Module, config: KGLACConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.extractor = OpenAICLIPTokenExtractor(clip_model, freeze=config.freeze_clip)
        self.alignment = LocalAlignmentHead(self.extractor.embed_dim, config)

    def forward(self, images: torch.Tensor, tokenized_text: torch.Tensor) -> KGLACOutput:
        feats = self.extractor(images, tokenized_text)
        return self.alignment(
            feats.image_global,
            feats.text_global,
            feats.image_patches,
            feats.text_tokens,
            feats.text_mask,
        )

    @torch.no_grad()
    def encode(self, images: torch.Tensor, tokenized_text: torch.Tensor) -> CLIPTokenOutput:
        return self.extractor(images, tokenized_text)

    def contrastive_loss(self, output: KGLACOutput) -> torch.Tensor:
        logits = output.s_final / self.config.contrastive_temperature
        labels = torch.arange(logits.shape[0], device=logits.device)
        loss_i = F.cross_entropy(logits, labels)
        loss_t = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_i + loss_t)

    def hard_negative_loss(
        self,
        images: torch.Tensor,
        pos_text: torch.Tensor,
        neg_text: torch.Tensor,
    ) -> torch.Tensor:
        pos = self.forward(images, pos_text).s_final.diag()
        neg = self.forward(images, neg_text).s_final.diag()
        target = torch.ones_like(pos)
        return F.margin_ranking_loss(pos, neg, target, margin=self.config.hard_margin)

    def multi_hard_negative_loss(
        self,
        images: torch.Tensor,
        pos_text: torch.Tensor,
        neg_text: torch.Tensor,
        group_ids: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        pos = self.forward(images, pos_text).s_final.diag()
        neg = self.forward(images, neg_text).s_final.diag()
        margins = F.relu(self.config.hard_margin - pos + neg)

        if reduction == "mean":
            return margins.mean()

        group_losses = []
        for group_id in torch.unique(group_ids):
            values = margins[group_ids == group_id]
            if reduction == "hardest":
                group_losses.append(values.max())
            elif reduction == "mean_hardest":
                group_losses.append(0.5 * (values.mean() + values.max()))
            else:
                raise ValueError(f"Unsupported hard negative reduction: {reduction}")
        return torch.stack(group_losses).mean()
