from dataclasses import dataclass


@dataclass
class KGLACConfig:
    model_name: str = "ViT-B/32"
    freeze_clip: bool = True
    local_weight: float = 0.25
    local_temperature: float = 0.07
    token_hidden_dim: int = 256
    use_gate: bool = True
    pooling: str = "max"
    hard_margin: float = 0.2
    contrastive_temperature: float = 0.07

    def validate(self) -> None:
        if self.pooling not in {"max", "softmax"}:
            raise ValueError(f"Unsupported pooling: {self.pooling}")
        if self.local_temperature <= 0:
            raise ValueError("local_temperature must be positive")
        if self.contrastive_temperature <= 0:
            raise ValueError("contrastive_temperature must be positive")
