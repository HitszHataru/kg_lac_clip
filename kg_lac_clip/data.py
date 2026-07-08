import json
from pathlib import Path
from typing import Any, Optional

from PIL import Image
from torch.utils.data import Dataset


class JsonlImageTextDataset(Dataset):
    def __init__(self, jsonl_path: str | Path, preprocess, image_root: str | Path | None = None):
        self.path = Path(jsonl_path)
        self.preprocess = preprocess
        self.image_root = Path(image_root) if image_root else None
        self.rows = []
        with self.path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "image" not in row or "text" not in row:
                    raise ValueError(f"{self.path}:{line_no} must contain image and text")
                self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        image_path = Path(row["image"])
        if self.image_root and not image_path.is_absolute():
            image_path = self.image_root / image_path
        image = Image.open(image_path).convert("RGB")
        hard_texts = row.get("hard_texts") or []
        hard_text = hard_texts[0] if hard_texts else None
        return {
            "image": self.preprocess(image),
            "text": str(row["text"]),
            "hard_text": hard_text,
            "image_path": str(image_path),
        }


class JsonlPairClassificationDataset(Dataset):
    def __init__(self, jsonl_path: str | Path, preprocess, image_root: str | Path | None = None):
        self.path = Path(jsonl_path)
        self.preprocess = preprocess
        self.image_root = Path(image_root) if image_root else None
        self.rows = []
        with self.path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "image" not in row or "candidates" not in row or "label" not in row:
                    raise ValueError(f"{self.path}:{line_no} must contain image, candidates and label")
                self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        image_path = Path(row["image"])
        if self.image_root and not image_path.is_absolute():
            image_path = self.image_root / image_path
        image = Image.open(image_path).convert("RGB")
        return {
            "image": self.preprocess(image),
            "candidates": [str(x) for x in row["candidates"]],
            "label": int(row["label"]),
            "image_path": str(image_path),
        }


def collate_image_text(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    return {
        "images": torch.stack([x["image"] for x in batch]),
        "texts": [x["text"] for x in batch],
        "hard_texts": [x["hard_text"] for x in batch],
        "image_paths": [x["image_path"] for x in batch],
    }


def collate_pair_classification(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    return {
        "images": torch.stack([x["image"] for x in batch]),
        "candidates": [x["candidates"] for x in batch],
        "labels": torch.tensor([x["label"] for x in batch], dtype=torch.long),
        "image_paths": [x["image_path"] for x in batch],
    }
