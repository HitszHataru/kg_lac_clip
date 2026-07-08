from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


@dataclass
class CLIPTokenOutput:
    image_global: torch.Tensor
    text_global: torch.Tensor
    image_patches: torch.Tensor
    text_tokens: torch.Tensor
    text_mask: torch.Tensor


class OpenAICLIPTokenExtractor(nn.Module):
    """Expose global and token-level features from OpenAI CLIP ViT models."""

    def __init__(self, clip_model: nn.Module, freeze: bool = True):
        super().__init__()
        self.clip = clip_model
        self.freeze = freeze
        if freeze:
            for param in self.clip.parameters():
                param.requires_grad_(False)

    @property
    def dtype(self):
        return self.clip.dtype

    @property
    def embed_dim(self) -> int:
        if hasattr(self.clip.visual, "output_dim"):
            return int(self.clip.visual.output_dim)
        return int(self.clip.text_projection.shape[1])

    def encode_image_tokens(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        visual = self.clip.visual
        if not hasattr(visual, "conv1") or not hasattr(visual, "transformer"):
            raise TypeError("KG-LAC currently supports OpenAI CLIP ViT visual backbones.")

        x = images.to(dtype=self.dtype)
        x = visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)
        cls = visual.class_embedding.to(x.dtype)
        cls = cls + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1)
        x = x + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x)

        x = x.permute(1, 0, 2)
        x = visual.transformer(x)
        x = x.permute(1, 0, 2)
        x = visual.ln_post(x)

        if visual.proj is not None:
            x = x @ visual.proj

        global_feat = x[:, 0, :]
        patch_feat = x[:, 1:, :]
        global_feat = _l2_normalize(global_feat)
        patch_feat = _l2_normalize(patch_feat)
        return global_feat.float(), patch_feat.float()

    def encode_text_tokens(self, tokenized_text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.clip.token_embedding(tokenized_text).type(self.dtype)
        x = x + self.clip.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.clip.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.clip.ln_final(x).type(self.dtype)
        x = x @ self.clip.text_projection

        eot_indices = tokenized_text.argmax(dim=-1)
        global_feat = x[torch.arange(x.shape[0], device=x.device), eot_indices]
        token_feat = _l2_normalize(x)
        global_feat = _l2_normalize(global_feat)
        mask = make_content_mask(tokenized_text)
        return global_feat.float(), token_feat.float(), mask

    def forward(self, images: torch.Tensor, tokenized_text: torch.Tensor) -> CLIPTokenOutput:
        grad_enabled = not self.freeze
        with torch.set_grad_enabled(grad_enabled):
            image_global, image_patches = self.encode_image_tokens(images)
            text_global, text_tokens, text_mask = self.encode_text_tokens(tokenized_text)
        return CLIPTokenOutput(
            image_global=image_global,
            text_global=text_global,
            image_patches=image_patches,
            text_tokens=text_tokens,
            text_mask=text_mask,
        )


def make_content_mask(tokenized_text: torch.Tensor, sot_token: int = 49406, eot_token: int = 49407) -> torch.Tensor:
    mask = tokenized_text.ne(0)
    mask = mask & tokenized_text.ne(sot_token)
    mask = mask & tokenized_text.ne(eot_token)
    if mask.sum(dim=1).min().item() == 0:
        fallback = tokenized_text.ne(0) & tokenized_text.ne(sot_token)
        mask = torch.where(mask.any(dim=1, keepdim=True), mask, fallback)
    return mask


def _l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)
