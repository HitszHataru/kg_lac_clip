import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def normalize_label(value: Any) -> str:
    return " ".join(str(value).replace("_", " ").replace(".", " ").lower().split())


def get_nested(row: dict[str, Any], key: str) -> Any:
    if key in row:
        return row[key]
    meta = row.get("meta")
    if isinstance(meta, dict) and key in meta:
        return meta[key]
    return None


def get_positive_text(row: dict[str, Any]) -> str:
    text = row.get("text")
    if text is None:
        text = row.get("positive_text")
    if text is None:
        raise KeyError("row must contain text or positive_text")
    return str(text)


def infer_last_two_keywords(text: str) -> tuple[str, str] | None:
    cleaned = normalize_label(text)
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", cleaned)
    tokens = [x for x in cleaned.split() if x not in {"a", "an", "the", "photo", "image", "of"}]
    if len(tokens) < 2:
        return None
    return tokens[-2], tokens[-1]


def extract_attr_object(row: dict[str, Any], attr_key: str, object_key: str, infer_last_two: bool) -> tuple[str, str] | None:
    attr = get_nested(row, attr_key)
    obj = get_nested(row, object_key)
    if attr is None:
        attr = get_nested(row, "attribute")
    if obj is None:
        obj = get_nested(row, "object")
    if attr is not None and obj is not None:
        attr_norm = normalize_label(attr)
        obj_norm = normalize_label(obj)
        if attr_norm and obj_norm:
            return attr_norm, obj_norm

    if infer_last_two:
        return infer_last_two_keywords(get_positive_text(row))
    return None


def load_rows(path: Path, attr_key: str, object_key: str, infer_last_two: bool) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "image" not in row or ("text" not in row and "positive_text" not in row):
                raise ValueError(f"{path}:{line_no} must contain image and text/positive_text")
            parsed = extract_attr_object(row, attr_key, object_key, infer_last_two)
            if parsed is None:
                row["_skip_reason"] = "missing_attr_object"
            else:
                row["_attr"], row["_obj"] = parsed
            row["_row_id"] = str(row.get("id") or row.get("sample_id") or f"row_{line_no:08d}")
            rows.append(row)
    return rows


def format_text(attr: str, obj: str, template: str | None, fallback: str) -> str:
    if template:
        return template.format(attr=attr, object=obj, obj=obj)
    return fallback


def dedupe_keep_order(items: list[dict[str, Any]], max_count: int) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for item in items:
        key = (item["text"], item["type"])
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
        if len(out) >= max_count:
            break
    return out


def build_candidates(
    row: dict[str, Any],
    by_object: dict[str, list[dict[str, Any]]],
    by_attr: dict[str, list[dict[str, Any]]],
    pair_support: Counter,
    attr_support: Counter,
    object_support: Counter,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    attr = row["_attr"]
    obj = row["_obj"]
    row_id = row["_row_id"]

    attr_candidates = []
    for candidate in by_object[obj]:
        if candidate["_row_id"] == row_id or candidate["_attr"] == attr:
            continue
        target_pair = (candidate["_attr"], candidate["_obj"])
        if pair_support[target_pair] < args.min_pair_support:
            continue
        neg_text = format_text(candidate["_attr"], candidate["_obj"], args.template, get_positive_text(candidate))
        attr_candidates.append(
            {
                "text": neg_text,
                "type": "attr_replace",
                "source": "closed_loop_same_object_diff_attr",
                "changed_from": attr,
                "changed_to": candidate["_attr"],
                "kept_object": obj,
                "matched_positive_id": candidate["_row_id"],
                "matched_positive_image": candidate["image"],
                "target_pair_support": pair_support[target_pair],
                "target_attr_support": attr_support[candidate["_attr"]],
                "target_object_support": object_support[candidate["_obj"]],
            }
        )

    object_candidates = []
    for candidate in by_attr[attr]:
        if candidate["_row_id"] == row_id or candidate["_obj"] == obj:
            continue
        target_pair = (candidate["_attr"], candidate["_obj"])
        if pair_support[target_pair] < args.min_pair_support:
            continue
        neg_text = format_text(candidate["_attr"], candidate["_obj"], args.template, get_positive_text(candidate))
        object_candidates.append(
            {
                "text": neg_text,
                "type": "object_replace",
                "source": "closed_loop_same_attr_diff_object",
                "kept_attribute": attr,
                "changed_from": obj,
                "changed_to": candidate["_obj"],
                "matched_positive_id": candidate["_row_id"],
                "matched_positive_image": candidate["image"],
                "target_pair_support": pair_support[target_pair],
                "target_attr_support": attr_support[candidate["_attr"]],
                "target_object_support": object_support[candidate["_obj"]],
            }
        )

    random.shuffle(attr_candidates)
    random.shuffle(object_candidates)
    selected = []
    selected.extend(dedupe_keep_order(attr_candidates, args.max_attr_negatives))
    selected.extend(dedupe_keep_order(object_candidates, args.max_object_negatives))
    random.shuffle(selected)
    return dedupe_keep_order(selected, args.max_negatives)


def strip_internal_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build closed-loop, explainable hard negative texts from existing positive samples."
    )
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--stats-json", default=None)
    parser.add_argument("--attr-key", default="attr")
    parser.add_argument("--object-key", default="obj")
    parser.add_argument("--infer-last-two", action="store_true")
    parser.add_argument("--template", default=None, help="Example: 'a photo of {attr} {object}'")
    parser.add_argument("--max-negatives", type=int, default=4)
    parser.add_argument("--max-attr-negatives", type=int, default=2)
    parser.add_argument("--max-object-negatives", type=int, default=2)
    parser.add_argument("--min-pair-support", type=int, default=1)
    parser.add_argument("--drop-without-negatives", action="store_true")
    parser.add_argument("--append-existing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    rows = load_rows(input_path, args.attr_key, args.object_key, args.infer_last_two)
    valid_rows = [row for row in rows if "_skip_reason" not in row]

    by_object = defaultdict(list)
    by_attr = defaultdict(list)
    pair_support = Counter()
    attr_support = Counter()
    object_support = Counter()

    for row in valid_rows:
        by_object[row["_obj"]].append(row)
        by_attr[row["_attr"]].append(row)
        pair_support[(row["_attr"], row["_obj"])] += 1
        attr_support[row["_attr"]] += 1
        object_support[row["_obj"]] += 1

    output_rows = []
    negative_type_counts = Counter()
    skipped_without_structure = len(rows) - len(valid_rows)
    skipped_without_negatives = 0

    for row in rows:
        if "_skip_reason" in row:
            if not args.drop_without_negatives:
                output_rows.append(strip_internal_fields(row))
            continue

        generated = build_candidates(row, by_object, by_attr, pair_support, attr_support, object_support, args)
        if not generated:
            skipped_without_negatives += 1
            if args.drop_without_negatives:
                continue

        out = strip_internal_fields(row)
        if args.append_existing:
            existing = out.get("negative_texts") or out.get("hard_texts") or []
            if isinstance(existing, (str, dict)):
                existing = [existing]
            out["negative_texts"] = list(existing) + generated
        else:
            out.pop("hard_text", None)
            out.pop("hard_texts", None)
            out["negative_texts"] = generated

        for item in generated:
            negative_type_counts[item["type"]] += 1
        output_rows.append(out)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in output_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "input_jsonl": str(input_path),
        "output_jsonl": str(output_path),
        "input_rows": len(rows),
        "output_rows": len(output_rows),
        "valid_structured_rows": len(valid_rows),
        "skipped_without_structure": skipped_without_structure,
        "rows_without_generated_negatives": skipped_without_negatives,
        "negative_type_counts": dict(negative_type_counts),
        "max_negatives": args.max_negatives,
        "max_attr_negatives": args.max_attr_negatives,
        "max_object_negatives": args.max_object_negatives,
        "min_pair_support": args.min_pair_support,
        "seed": args.seed,
    }

    if args.stats_json:
        stats_path = Path(args.stats_json)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
