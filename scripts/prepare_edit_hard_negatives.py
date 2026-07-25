import argparse
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image


@dataclass(frozen=True)
class DatasetPreset:
    dataset_id: str
    split: str
    source_image: str | None
    edited_image: str | None
    source_text: str | None
    edited_text: str | None
    instruction: str | None
    note: str


PRESETS = {
    "instructpix2pix_clip_filtered": DatasetPreset(
        dataset_id="timbrooks/instructpix2pix-clip-filtered",
        split="train",
        source_image="original_image",
        edited_image="edited_image",
        source_text="original_prompt",
        edited_text="edited_prompt",
        instruction="edit_prompt",
        note="Best first choice: paired original/edited images with original/edited captions.",
    ),
    "instructpix2pix_1000": DatasetPreset(
        dataset_id="fusing/instructpix2pix-1000-samples",
        split="train",
        source_image="input_image",
        edited_image="edited_image",
        source_text=None,
        edited_text=None,
        instruction="edit_prompt",
        note="Small smoke-test dataset. It usually lacks before/after captions, so it is not a clean CLIP-caption training source unless caption columns are provided.",
    ),
    "magicbrush": DatasetPreset(
        dataset_id="osunlp/MagicBrush",
        split="train",
        source_image="source_img",
        edited_image="target_img",
        source_text=None,
        edited_text=None,
        instruction="instruction",
        note="High-quality manually annotated edits, but public rows are mainly image pairs plus instruction; use after adding captions.",
    ),
    "emu_edit": DatasetPreset(
        dataset_id="facebook/emu_edit_test_set",
        split="train",
        source_image="image",
        edited_image=None,
        source_text="input_caption",
        edited_text="output_caption",
        instruction="edit",
        note="Useful for caption-level edit negatives; target edited images are not always available in the public test set.",
    ),
}


COLUMN_ALIASES = {
    "source_image": ["original_image", "input_image", "source_img", "source_image", "image"],
    "edited_image": ["edited_image", "target_img", "target_image", "output_image"],
    "source_text": [
        "original_prompt",
        "input_prompt",
        "source_prompt",
        "input_caption",
        "source_caption",
        "before_caption",
        "original_caption",
    ],
    "edited_text": [
        "edited_prompt",
        "output_prompt",
        "target_prompt",
        "output_caption",
        "target_caption",
        "after_caption",
        "edited_caption",
    ],
    "instruction": ["edit_prompt", "instruction", "edit", "instruction_text"],
}


def import_datasets():
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Please install optional dependency: pip install datasets huggingface_hub") from exc
    return load_dataset


def slugify(value: str, max_len: int = 80) -> str:
    value = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip())
    value = value.strip("._-").lower()
    return value[:max_len] or "sample"


def get_first_existing(row: dict[str, Any], primary: str | None, aliases: list[str]) -> Any:
    candidates = []
    if primary:
        candidates.append(primary)
    candidates.extend([x for x in aliases if x not in candidates])
    for column in candidates:
        if column in row and row[column] is not None:
            return row[column]
    return None


def text_value(row: dict[str, Any], primary: str | None, aliases: list[str]) -> str | None:
    value = get_first_existing(row, primary, aliases)
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text or None


def image_value(row: dict[str, Any], primary: str | None, aliases: list[str]) -> Any:
    return get_first_existing(row, primary, aliases)


def save_image(value: Any, path: Path) -> bool:
    if value is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, Image.Image):
        value.convert("RGB").save(path, quality=95)
        return True
    if isinstance(value, str):
        src = Path(value)
        if src.exists():
            Image.open(src).convert("RGB").save(path, quality=95)
            return True
    if isinstance(value, dict):
        if "path" in value and value["path"]:
            src = Path(value["path"])
            if src.exists():
                Image.open(src).convert("RGB").save(path, quality=95)
                return True
        if "bytes" in value and value["bytes"]:
            import io

            Image.open(io.BytesIO(value["bytes"])).convert("RGB").save(path, quality=95)
            return True
    return False


def iter_dataset_rows(dataset: Iterable[dict[str, Any]], max_samples: int | None) -> Iterable[tuple[int, dict[str, Any]]]:
    for idx, row in enumerate(dataset):
        if max_samples is not None and idx >= max_samples:
            break
        yield idx, row


def make_negative(
    text: str,
    negative_type: str,
    source: str,
    instruction: str | None,
    pair_id: str,
    paired_image: str | None,
) -> dict[str, Any]:
    negative = {
        "text": text,
        "type": negative_type,
        "source": source,
        "edit_pair_id": pair_id,
    }
    if instruction:
        negative["edit_instruction"] = instruction
    if paired_image:
        negative["paired_image"] = paired_image
    return negative


def build_rows_for_edit_pair(
    dataset_key: str,
    idx: int,
    row: dict[str, Any],
    preset: DatasetPreset,
    image_root: Path,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    source_text = text_value(row, args.source_text_column or preset.source_text, COLUMN_ALIASES["source_text"])
    edited_text = text_value(row, args.edited_text_column or preset.edited_text, COLUMN_ALIASES["edited_text"])
    instruction = text_value(row, args.instruction_column or preset.instruction, COLUMN_ALIASES["instruction"])
    source_image = image_value(row, args.source_image_column or preset.source_image, COLUMN_ALIASES["source_image"])
    edited_image = image_value(row, args.edited_image_column or preset.edited_image, COLUMN_ALIASES["edited_image"])
    pair_id = str(row.get("id") or row.get("sample_id") or f"{dataset_key}_{idx:08d}")
    safe_pair = slugify(pair_id)

    stats = {
        "missing_source_image": int(source_image is None),
        "missing_edited_image": int(edited_image is None),
        "missing_source_text": int(source_text is None),
        "missing_edited_text": int(edited_text is None),
        "saved_source_image": 0,
        "saved_edited_image": 0,
        "rows": 0,
    }

    source_rel = f"{dataset_key}/{safe_pair}_source.jpg"
    edited_rel = f"{dataset_key}/{safe_pair}_edited.jpg"
    source_saved = save_image(source_image, image_root / source_rel)
    edited_saved = save_image(edited_image, image_root / edited_rel)
    stats["saved_source_image"] = int(source_saved)
    stats["saved_edited_image"] = int(edited_saved)

    out_rows = []
    can_build_source_row = source_saved and source_text and edited_text
    can_build_edited_row = edited_saved and source_text and edited_text

    if args.paired_only and not (can_build_source_row and can_build_edited_row):
        return [], stats

    if args.include_source_row and can_build_source_row:
        out_rows.append(
            {
                "id": f"{pair_id}::source",
                "image": source_rel,
                "text": source_text,
                "meta": {
                    "dataset": preset.dataset_id,
                    "dataset_key": dataset_key,
                    "edit_pair_id": pair_id,
                    "role": "source",
                    "edit_instruction": instruction,
                },
                "negative_texts": [
                    make_negative(
                        edited_text,
                        "edit_target_caption_negative",
                        "edit_pair_source_vs_target_caption",
                        instruction,
                        pair_id,
                        edited_rel if edited_saved else None,
                    )
                ],
            }
        )

    if args.include_edited_row and can_build_edited_row:
        out_rows.append(
            {
                "id": f"{pair_id}::edited",
                "image": edited_rel,
                "text": edited_text,
                "meta": {
                    "dataset": preset.dataset_id,
                    "dataset_key": dataset_key,
                    "edit_pair_id": pair_id,
                    "role": "edited",
                    "edit_instruction": instruction,
                },
                "negative_texts": [
                    make_negative(
                        source_text,
                        "edit_source_caption_negative",
                        "edit_pair_target_vs_source_caption",
                        instruction,
                        pair_id,
                        source_rel if source_saved else None,
                    )
                ],
            }
        )

    stats["rows"] = len(out_rows)
    return out_rows, stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare KG-LAC hard-negative data from image editing datasets.")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="instructpix2pix_clip_filtered")
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--stats-json", default=None)
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--shuffle-buffer", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--paired-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-source-row", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-edited-row", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--source-image-column", default=None)
    parser.add_argument("--edited-image-column", default=None)
    parser.add_argument("--source-text-column", default=None)
    parser.add_argument("--edited-text-column", default=None)
    parser.add_argument("--instruction-column", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    load_dataset = import_datasets()
    preset = PRESETS[args.preset]
    dataset_id = args.dataset_id or preset.dataset_id
    split = args.split or preset.split
    image_root = Path(args.image_root)
    output_path = Path(args.output_jsonl)

    dataset = load_dataset(dataset_id, split=split, streaming=args.streaming)
    if args.shuffle:
        if args.streaming:
            dataset = dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
        else:
            dataset = dataset.shuffle(seed=args.seed)

    out_rows = []
    aggregate = {
        "processed_samples": 0,
        "output_rows": 0,
        "missing_source_image": 0,
        "missing_edited_image": 0,
        "missing_source_text": 0,
        "missing_edited_text": 0,
        "saved_source_image": 0,
        "saved_edited_image": 0,
        "skipped_samples": 0,
    }

    for idx, row in iter_dataset_rows(dataset, args.max_samples):
        rows, stats = build_rows_for_edit_pair(args.preset, idx, row, preset, image_root, args)
        aggregate["processed_samples"] += 1
        for key in stats:
            if key == "rows":
                continue
            aggregate[key] += stats[key]
        if rows:
            out_rows.extend(rows)
        else:
            aggregate["skipped_samples"] += 1

    aggregate["output_rows"] = len(out_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "preset": args.preset,
        "dataset_id": dataset_id,
        "split": split,
        "note": preset.note,
        "output_jsonl": str(output_path),
        "image_root": str(image_root),
        "paired_only": args.paired_only,
        "max_samples": args.max_samples,
        **aggregate,
    }
    if args.stats_json:
        stats_path = Path(args.stats_json)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
