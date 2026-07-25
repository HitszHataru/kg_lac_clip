import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import clip


def normalize_text_label(text):
    return " ".join(str(text).replace("_", " ").replace(".", " ").split()).lower()


def make_prompt(label):
    return f"a photo of {normalize_text_label(label)}"


def parse_pair(pair):
    norm = normalize_text_label(pair)
    if " " not in norm:
        return "", norm
    attr, obj = norm.split(" ", 1)
    return attr, obj


def resolve_compositional_image(root, item, dataset_name):
    if dataset_name == "UT-Zappos50K":
        keys = ["_image", "image"]
        bases = [root / "images", root / "ut-zap50k-images"]
    else:
        keys = ["image"]
        bases = [root / "images"]

    for key in keys:
        if key not in item:
            continue
        rel = item[key]
        candidates = []
        for base in bases:
            candidates.append(base / rel)
            parts = Path(rel).parts
            if len(parts) > 1:
                candidates.append(base / Path(parts[0].replace("_", " ")) / Path(*parts[1:]))
        for path in candidates:
            if path.exists():
                return path
    return None


def load_compositional(dataset_name, data_root):
    root_name = {
        "MIT-States": "MIT-States",
        "UT-Zappos50K": "UT_Zappos50K",
        "C-GQA": "C-GQA",
    }[dataset_name]
    root = Path(data_root) / root_name
    meta_path = root / "annotation" / "metadata_compositional-split-natural.t7"
    pair_path = root / "annotation" / "test_pairs.txt"
    data = torch.load(meta_path, map_location="cpu", weights_only=False)
    pairs = [line.strip() for line in pair_path.read_text().splitlines() if line.strip()]
    pair_norm = [normalize_text_label(x) for x in pairs]
    pair_to_idx = {x: i for i, x in enumerate(pair_norm)}
    parsed_pairs = [parse_pair(x) for x in pairs]

    rows = []
    skipped = 0
    for idx, item in enumerate(data):
        attr = normalize_text_label(item.get("attr", ""))
        obj = normalize_text_label(item.get("obj", ""))
        label = normalize_text_label(f"{attr} {obj}")
        if label not in pair_to_idx:
            skipped += 1
            continue
        image_path = resolve_compositional_image(root, item, dataset_name)
        if image_path is None:
            skipped += 1
            continue
        pair_idx = pair_to_idx[label]
        rows.append(
            {
                "id": str(item.get("id") or item.get("image") or f"{dataset_name}_{idx:08d}"),
                "image": str(image_path),
                "text": make_prompt(label),
                "label": pair_idx,
                "pair": pairs[pair_idx],
                "attr": attr,
                "obj": obj,
                "set": item.get("set", "unknown"),
            }
        )
    return rows, pairs, pair_norm, parsed_pairs, skipped


@torch.no_grad()
def encode_texts(model, prompts, device, batch_size):
    outputs = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="encode texts", leave=False):
        tokens = clip.tokenize(prompts[start : start + batch_size], truncate=True).to(device)
        feats = model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        outputs.append(feats.float().cpu())
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def encode_images(model, preprocess, rows, device, batch_size):
    outputs = []
    for start in tqdm(range(0, len(rows), batch_size), desc="encode images", leave=False):
        batch_rows = rows[start : start + batch_size]
        images = torch.stack([preprocess(Image.open(row["image"]).convert("RGB")) for row in batch_rows]).to(device)
        feats = model.encode_image(images)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        outputs.append(feats.float().cpu())
    return torch.cat(outputs, dim=0)


def negative_type(gt_attr, gt_obj, pred_attr, pred_obj):
    if pred_idx_has_empty(pred_attr, pred_obj):
        return "unknown_topk_negative"
    if gt_obj == pred_obj and gt_attr != pred_attr:
        return "clip_topk_attr_confusion"
    if gt_attr == pred_attr and gt_obj != pred_obj:
        return "clip_topk_object_confusion"
    if gt_attr != pred_attr and gt_obj != pred_obj:
        return "clip_topk_pair_confusion"
    return "clip_topk_duplicate"


def pred_idx_has_empty(attr, obj):
    return not attr or not obj


def build_topk_record(row, top_indices, top_scores, pairs, parsed_pairs):
    gt_attr = row["attr"]
    gt_obj = row["obj"]
    candidates = []
    for rank, (idx, score) in enumerate(zip(top_indices, top_scores), start=1):
        pred_attr, pred_obj = parsed_pairs[int(idx)]
        candidates.append(
            {
                "rank": rank,
                "pair_index": int(idx),
                "pair": pairs[int(idx)],
                "text": make_prompt(pairs[int(idx)]),
                "score": float(score),
                "is_label": int(idx) == int(row["label"]),
                "same_attr": pred_attr == gt_attr,
                "same_object": pred_obj == gt_obj,
                "negative_type": negative_type(gt_attr, gt_obj, pred_attr, pred_obj),
            }
        )
    return {
        "id": row["id"],
        "image": row["image"],
        "text": row["text"],
        "label": int(row["label"]),
        "pair": row["pair"],
        "attr": row["attr"],
        "obj": row["obj"],
        "set": row["set"],
        "topk": candidates,
    }


def select_negatives(record, max_negatives, fine_grained_first):
    wrong = [x for x in record["topk"] if not x["is_label"]]
    if fine_grained_first:
        priority = {
            "clip_topk_attr_confusion": 0,
            "clip_topk_object_confusion": 1,
            "clip_topk_pair_confusion": 2,
            "unknown_topk_negative": 3,
            "clip_topk_duplicate": 4,
        }
        wrong = sorted(wrong, key=lambda x: (priority.get(x["negative_type"], 9), x["rank"]))
    selected = []
    seen = set()
    for item in wrong:
        if item["text"] in seen:
            continue
        seen.add(item["text"])
        selected.append(
            {
                "text": item["text"],
                "type": item["negative_type"],
                "source": "origin_clip_topk_mining",
                "origin_clip_rank": item["rank"],
                "origin_clip_score": item["score"],
                "pair": item["pair"],
                "pair_index": item["pair_index"],
                "same_attr": item["same_attr"],
                "same_object": item["same_object"],
            }
        )
        if len(selected) >= max_negatives:
            break
    return selected


def metric_from_records(records):
    top1 = 0
    top5 = 0
    attr_correct = 0
    obj_correct = 0
    attr_confusions = 0
    object_confusions = 0
    pair_confusions = 0
    for record in records:
        topk = record["topk"]
        if not topk:
            continue
        top1_item = topk[0]
        top1 += int(top1_item["is_label"])
        top5 += int(any(x["is_label"] for x in topk[:5]))
        attr_correct += int(top1_item["same_attr"])
        obj_correct += int(top1_item["same_object"])
        attr_confusions += int(top1_item["negative_type"] == "clip_topk_attr_confusion")
        object_confusions += int(top1_item["negative_type"] == "clip_topk_object_confusion")
        pair_confusions += int(top1_item["negative_type"] == "clip_topk_pair_confusion")
    n = max(1, len(records))
    return {
        "top1": top1 / n,
        "top5": top5 / n,
        "attr_acc_at_top1": attr_correct / n,
        "object_acc_at_top1": obj_correct / n,
        "top1_attr_confusion": attr_confusions / n,
        "top1_object_confusion": object_confusions / n,
        "top1_pair_confusion": pair_confusions / n,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Mine hard negatives from original CLIP top-k predictions.")
    parser.add_argument("--dataset", choices=["MIT-States", "UT-Zappos50K", "C-GQA"], default="MIT-States")
    parser.add_argument("--data-root", default="/home/data")
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="train")
    parser.add_argument("--model", default="ViT-B/32")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-negatives", type=int, default=5)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-batch-size", type=int, default=64)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--topk-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--stats-json", default=None)
    parser.add_argument("--only-errors", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fine-grained-first", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--relative-image-root", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    started = time.time()
    rows, pairs, pair_norm, parsed_pairs, skipped = load_compositional(args.dataset, args.data_root)
    if args.split != "all":
        rows = [row for row in rows if row["set"] == args.split]
    random.shuffle(rows)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    prompts = [make_prompt(pair) for pair in pairs]
    model, preprocess = clip.load(args.model, device=device, jit=False)
    model.eval()
    text_emb = encode_texts(model, prompts, device, args.text_batch_size)
    image_emb = encode_images(model, preprocess, rows, device, args.image_batch_size)
    scores = image_emb @ text_emb.t()
    top_scores, top_indices = scores.topk(min(args.top_k, scores.shape[1]), dim=1)

    records = []
    train_rows = []
    type_counts = {}
    for row_idx, row in enumerate(rows):
        record = build_topk_record(
            row,
            top_indices[row_idx].tolist(),
            top_scores[row_idx].tolist(),
            pairs,
            parsed_pairs,
        )
        records.append(record)
        negatives = select_negatives(record, args.max_negatives, args.fine_grained_first)
        if args.only_errors and record["topk"] and record["topk"][0]["is_label"]:
            continue
        if not negatives:
            continue
        image_path = row["image"]
        if args.relative_image_root:
            try:
                image_path = str(Path(image_path).relative_to(Path(args.relative_image_root)))
            except ValueError:
                image_path = row["image"]
        out_row = {
            "id": row["id"],
            "image": image_path,
            "text": row["text"],
            "meta": {
                "dataset": args.dataset,
                "split": row["set"],
                "label": int(row["label"]),
                "pair": row["pair"],
                "attr": row["attr"],
                "obj": row["obj"],
                "top1_correct": bool(record["topk"][0]["is_label"]) if record["topk"] else False,
                "mining_model": args.model,
            },
            "negative_texts": negatives,
        }
        for neg in negatives:
            type_counts[neg["type"]] = type_counts.get(neg["type"], 0) + 1
        train_rows.append(out_row)

    topk_path = Path(args.topk_jsonl)
    topk_path.parent.mkdir(parents=True, exist_ok=True)
    with topk_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "dataset": args.dataset,
        "split": args.split,
        "model": args.model,
        "device": device,
        "top_k": args.top_k,
        "max_negatives": args.max_negatives,
        "only_errors": args.only_errors,
        "fine_grained_first": args.fine_grained_first,
        "num_candidate_pairs": len(pairs),
        "loaded_rows": len(rows),
        "skipped_total": skipped,
        "topk_records": len(records),
        "output_rows": len(train_rows),
        "negative_type_counts": type_counts,
        "metrics": metric_from_records(records),
        "topk_jsonl": str(topk_path),
        "output_jsonl": str(output_path),
        "elapsed_sec": round(time.time() - started, 2),
    }
    if args.stats_json:
        stats_path = Path(args.stats_json)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
