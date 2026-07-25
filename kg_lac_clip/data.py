import json
from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset


def normalize_negative_texts(row: dict[str, Any]) -> list[dict[str, Any]]:
    negatives = row.get("negative_texts")
    if negatives is None:
        negatives = row.get("hard_negatives")
    if negatives is None:
        negatives = row.get("hard_texts")
    if negatives is None and row.get("hard_text") is not None:
        negatives = [row["hard_text"]]
    if negatives is None:
        negatives = []
    if isinstance(negatives, (str, dict)):
        negatives = [negatives]

    normalized = []
    for item in negatives:
        if item is None:
            continue
        if isinstance(item, str):
            text = item
            meta = {}
        elif isinstance(item, dict):
            text = item.get("text") or item.get("negative_text") or item.get("hard_text")
            meta = {k: v for k, v in item.items() if k not in {"text", "negative_text", "hard_text"}}
        else:
            text = str(item)
            meta = {}
        if text:
            normalized.append({"text": str(text), **meta})
    return normalized


def get_positive_text(row: dict[str, Any]) -> str:
    text = row.get("text")
    if text is None:
        text = row.get("positive_text")
    if text is None:
        raise KeyError("row must contain text or positive_text")
    return str(text)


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
                if "image" not in row or ("text" not in row and "positive_text" not in row):
                    raise ValueError(f"{self.path}:{line_no} must contain image and text/positive_text")
                self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        image_path = Path(row["image"])
        if self.image_root and not image_path.is_absolute():
            image_path = self.image_root / image_path
        image = Image.open(image_path).convert("RGB")
        negative_texts = normalize_negative_texts(row)
        return {
            "image": self.preprocess(image),
            "text": get_positive_text(row),
            "negative_texts": negative_texts,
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
        "negative_texts": [x["negative_texts"] for x in batch],
        "hard_texts": [[n["text"] for n in x["negative_texts"]] for x in batch],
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
