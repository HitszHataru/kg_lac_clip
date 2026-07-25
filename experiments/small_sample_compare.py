import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import clip
from kg_lac_clip import KGLACConfig, KGLACModel


DATA_ROOT = Path("/home/data")


def normalize_text_label(text):
    return " ".join(str(text).replace("_", " ").replace(".", " ").split()).lower()


def make_prompt(label):
    return f"a photo of {normalize_text_label(label)}"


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
        for p in candidates:
            if p.exists():
                return p
    return None


def load_compositional(dataset_name, root_name):
    root = DATA_ROOT / root_name
    meta_path = root / "annotation" / "metadata_compositional-split-natural.t7"
    pair_path = root / "annotation" / "test_pairs.txt"
    data = torch.load(meta_path, map_location="cpu", weights_only=False)
    pairs = [line.strip() for line in pair_path.read_text().splitlines() if line.strip()]
    pair_norm = [normalize_text_label(x) for x in pairs]
    pair_to_idx = {x: i for i, x in enumerate(pair_norm)}

    rows = []
    skipped = 0
    for item in data:
        label = normalize_text_label(f"{item.get('attr', '')} {item.get('obj', '')}")
        if label not in pair_to_idx:
            skipped += 1
            continue
        image_path = resolve_compositional_image(root, item, dataset_name)
        if image_path is None:
            skipped += 1
            continue
        rows.append(
            {
                "image": str(image_path),
                "text": make_prompt(label),
                "label": pair_to_idx[label],
                "pair": pairs[pair_to_idx[label]],
                "set": item.get("set", "unknown"),
                "attr": normalize_text_label(item.get("attr", "")),
                "obj": normalize_text_label(item.get("obj", "")),
            }
        )
    return rows, pairs, pair_norm, skipped


def build_hard_negative_map(pairs, max_negatives=4, max_attr_negatives=2, max_object_negatives=2):
    parsed = []
    for idx, pair in enumerate(pairs):
        norm = normalize_text_label(pair)
        if " " not in norm:
            continue
        attr, obj = norm.split(" ", 1)
        parsed.append((idx, attr, obj, pair))

    by_obj = defaultdict(list)
    by_attr = defaultdict(list)
    for idx, attr, obj, pair in parsed:
        by_obj[obj].append((idx, attr, obj, pair))
        by_attr[attr].append((idx, attr, obj, pair))

    hard = {}
    for idx, attr, obj, pair in parsed:
        candidates = []
        attr_candidates = [x for x in by_obj[obj] if x[1] != attr]
        object_candidates = [x for x in by_attr[attr] if x[2] != obj]
        candidates.extend(attr_candidates[:max_attr_negatives])
        candidates.extend(object_candidates[:max_object_negatives])
        texts = []
        seen = set()
        for candidate in candidates:
            text = make_prompt(candidate[3])
            if text in seen:
                continue
            seen.add(text)
            texts.append(text)
            if len(texts) >= max_negatives:
                break
        if texts:
            hard[idx] = texts
    return hard


class ImageTextRows(Dataset):
    def __init__(self, rows, preprocess, hard_map):
        self.rows = rows
        self.preprocess = preprocess
        self.hard_map = hard_map

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        image = Image.open(row["image"]).convert("RGB")
        return {
            "image": self.preprocess(image),
            "text": row["text"],
            "negative_texts": [{"text": text} for text in self.hard_map.get(row["label"], [])],
            "label": row["label"],
        }


def collate_train(batch):
    return {
        "images": torch.stack([x["image"] for x in batch]),
        "texts": [x["text"] for x in batch],
        "negative_texts": [x["negative_texts"] for x in batch],
        "labels": torch.tensor([x["label"] for x in batch], dtype=torch.long),
    }


def flatten_hard_negatives(batch):
    image_indices = []
    pos_texts = []
    neg_texts = []
    group_ids = []
    for row_idx, negatives in enumerate(batch["negative_texts"]):
        for neg in negatives:
            image_indices.append(row_idx)
            pos_texts.append(batch["texts"][row_idx])
            neg_texts.append(neg["text"] if isinstance(neg, dict) else str(neg))
            group_ids.append(row_idx)
    return image_indices, pos_texts, neg_texts, group_ids


@torch.no_grad()
def encode_texts_baseline(model, prompts, device, batch_size):
    outs = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="origin text", leave=False):
        tokens = clip.tokenize(prompts[start : start + batch_size], truncate=True).to(device)
        feats = model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        outs.append(feats.float().cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def encode_images_baseline(model, preprocess, rows, device, batch_size):
    outs = []
    labels = []
    for start in tqdm(range(0, len(rows), batch_size), desc="origin image", leave=False):
        batch_rows = rows[start : start + batch_size]
        images = torch.stack([preprocess(Image.open(x["image"]).convert("RGB")) for x in batch_rows]).to(device)
        feats = model.encode_image(images)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        outs.append(feats.float().cpu())
        labels.extend([x["label"] for x in batch_rows])
    return torch.cat(outs, dim=0), labels


def metric_from_scores(scores, labels, pair_norm):
    top = scores.topk(min(5, scores.shape[1]), dim=1).indices.cpu().numpy()
    top1 = 0
    top5 = 0
    attr_correct = 0
    obj_correct = 0
    for i, pred in enumerate(top):
        gt = int(labels[i])
        p0 = int(pred[0])
        top1 += int(p0 == gt)
        top5 += int(gt in pred[:5])
        pred_attr, pred_obj = pair_norm[p0].split(" ", 1)
        gt_attr, gt_obj = pair_norm[gt].split(" ", 1)
        attr_correct += int(pred_attr == gt_attr)
        obj_correct += int(pred_obj == gt_obj)
    n = max(1, len(labels))
    return {
        "top1": top1 / n,
        "top5": top5 / n,
        "attr_acc": attr_correct / n,
        "obj_acc": obj_correct / n,
    }


@torch.no_grad()
def eval_origin_clip(clip_model, preprocess, rows, prompts, pair_norm, device, args):
    text_emb = encode_texts_baseline(clip_model, prompts, device, args.text_batch_size)
    image_emb, labels = encode_images_baseline(clip_model, preprocess, rows, device, args.image_batch_size)
    scores = image_emb @ text_emb.t()
    return metric_from_scores(scores, labels, pair_norm)


@torch.no_grad()
def eval_kg_lac(model, preprocess, rows, prompts, pair_norm, device, args):
    labels = [x["label"] for x in rows]
    all_scores = []
    model.eval()
    for row in tqdm(rows, desc="kg-lac eval images"):
        image = preprocess(Image.open(row["image"]).convert("RGB")).unsqueeze(0).to(device)
        chunks = []
        for start in range(0, len(prompts), args.candidate_chunk_size):
            chunk = prompts[start : start + args.candidate_chunk_size]
            images = image.repeat(len(chunk), 1, 1, 1)
            tokens = clip.tokenize(chunk, truncate=True).to(device)
            output = model(images, tokens)
            chunks.append(output.s_final.diag().detach().cpu())
        all_scores.append(torch.cat(chunks, dim=0))
    scores = torch.stack(all_scores)
    return metric_from_scores(scores, labels, pair_norm)


def train_kg_lac(model, preprocess, rows, hard_map, device, args):
    dataset = ImageTextRows(rows, preprocess, hard_map)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_train,
    )
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    model.train()
    losses = []
    for epoch in range(1, args.epochs + 1):
        running = 0.0
        steps = 0
        pbar = tqdm(loader, desc=f"train epoch {epoch}/{args.epochs}")
        for batch in pbar:
            images = batch["images"].to(device, non_blocking=True)
            tokens = clip.tokenize(batch["texts"], truncate=True).to(device)
            hard_indices, pos_texts, neg_texts, group_ids = flatten_hard_negatives(batch)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device == "cuda"):
                output = model(images, tokens)
                loss = model.contrastive_loss(output)
                if hard_indices:
                    hard_index_tensor = torch.tensor(hard_indices, device=device, dtype=torch.long)
                    group_id_tensor = torch.tensor(group_ids, device=device, dtype=torch.long)
                    hard_images = images.index_select(0, hard_index_tensor)
                    pos_tokens = clip.tokenize(pos_texts, truncate=True).to(device)
                    neg_tokens = clip.tokenize(neg_texts, truncate=True).to(device)
                    loss = loss + args.hard_weight * model.multi_hard_negative_loss(
                        hard_images,
                        pos_tokens,
                        neg_tokens,
                        group_id_tensor,
                        reduction=args.hard_reduction,
                    )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach().cpu())
            steps += 1
            pbar.set_postfix(loss=running / max(1, steps))
        losses.append(running / max(1, steps))
    return losses


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["MIT-States", "UT-Zappos50K", "C-GQA"], default="MIT-States")
    parser.add_argument("--model", default="ViT-B/32")
    parser.add_argument("--train-size", type=int, default=128)
    parser.add_argument("--test-size", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--local-weight", type=float, default=0.25)
    parser.add_argument("--hard-weight", type=float, default=0.5)
    parser.add_argument("--hard-reduction", choices=["mean", "hardest", "mean_hardest"], default="mean_hardest")
    parser.add_argument("--max-negatives", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-batch-size", type=int, default=64)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--candidate-chunk-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output-dir", default="/home/wyt/kg_lac_clip/outputs/small_sample")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    root_name = {
        "MIT-States": "MIT-States",
        "UT-Zappos50K": "UT_Zappos50K",
        "C-GQA": "C-GQA",
    }[args.dataset]
    rows, pairs, pair_norm, skipped = load_compositional(args.dataset, root_name)
    train_rows = [x for x in rows if x["set"] == "train"]
    test_rows = [x for x in rows if x["set"] == "test"]
    random.shuffle(train_rows)
    random.shuffle(test_rows)
    train_rows = train_rows[: args.train_size]
    test_rows = test_rows[: args.test_size]
    prompts = [make_prompt(x) for x in pairs]
    hard_map = build_hard_negative_map(pairs, max_negatives=args.max_negatives)

    clip_model, preprocess = clip.load(args.model, device=device, jit=False)
    clip_model.eval()

    started = time.time()
    origin_before = eval_origin_clip(clip_model, preprocess, test_rows, prompts, pair_norm, device, args)

    config = KGLACConfig(
        model_name=args.model,
        freeze_clip=True,
        local_weight=args.local_weight,
        hard_margin=0.2,
        pooling="max",
    )
    kg_model = KGLACModel(clip_model, config).to(device)
    untrained = eval_kg_lac(kg_model, preprocess, test_rows, prompts, pair_norm, device, args)
    losses = train_kg_lac(kg_model, preprocess, train_rows, hard_map, device, args)
    trained = eval_kg_lac(kg_model, preprocess, test_rows, prompts, pair_norm, device, args)

    result = {
        "dataset": args.dataset,
        "model": args.model,
        "device": device,
        "seed": args.seed,
        "train_size": len(train_rows),
        "test_size": len(test_rows),
        "num_candidate_pairs": len(pairs),
        "skipped_total": skipped,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "local_weight": args.local_weight,
        "hard_weight": args.hard_weight,
        "hard_reduction": args.hard_reduction,
        "max_negatives": args.max_negatives,
        "losses": losses,
        "metrics": {
            "origin_clip": origin_before,
            "kg_lac_untrained": untrained,
            "kg_lac_trained": trained,
        },
        "elapsed_sec": round(time.time() - started, 2),
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = (
        f"{args.dataset.lower().replace('-', '_')}_{args.model.replace('/', '_')}"
        f"_tr{len(train_rows)}_te{len(test_rows)}_ep{args.epochs}_lw{args.local_weight}_small_compare.json"
    )
    out_path = out_dir / out_name
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"saved={out_path}")


if __name__ == "__main__":
    main()
