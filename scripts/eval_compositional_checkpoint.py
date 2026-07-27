import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import clip
from kg_lac_clip import KGLACConfig, KGLACModel


def normalize_text_label(text):
    return " ".join(str(text).replace("_", " ").replace(".", " ").split()).lower()


def make_prompt(label):
    return f"a photo of {normalize_text_label(label)}"


def parse_pair(pair):
    norm = normalize_text_label(pair)
    if " " not in norm:
        return "", norm
    return norm.split(" ", 1)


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


def load_compositional(dataset_name, data_root, split):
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

    rows = []
    skipped = 0
    for idx, item in enumerate(data):
        if split != "all" and item.get("set", "unknown") != split:
            continue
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
        label_idx = pair_to_idx[label]
        rows.append(
            {
                "id": str(item.get("id") or item.get("image") or f"{dataset_name}_{idx:08d}"),
                "image": str(image_path),
                "label": label_idx,
                "pair": pairs[label_idx],
                "attr": attr,
                "obj": obj,
                "set": item.get("set", "unknown"),
            }
        )
    return rows, pairs, pair_norm, skipped


@torch.no_grad()
def encode_texts_origin(model, prompts, device, batch_size):
    outputs = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="origin text", leave=False):
        tokens = clip.tokenize(prompts[start : start + batch_size], truncate=True).to(device)
        feats = model.encode_text(tokens)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        outputs.append(feats.float().cpu())
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def eval_origin(model, preprocess, rows, prompts, device, args):
    text_emb = encode_texts_origin(model, prompts, device, args.text_batch_size)
    scores = []
    for start in tqdm(range(0, len(rows), args.image_batch_size), desc="origin image"):
        batch_rows = rows[start : start + args.image_batch_size]
        images = torch.stack([preprocess(Image.open(x["image"]).convert("RGB")) for x in batch_rows]).to(device)
        feats = model.encode_image(images)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        scores.append((feats.float().cpu() @ text_emb.t()).cpu())
    return torch.cat(scores, dim=0)


def load_kg_lac_checkpoint(clip_model, checkpoint_path, device, args):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config_data = checkpoint.get("config", {})
    config = KGLACConfig(
        model_name=args.model,
        freeze_clip=True,
        local_weight=float(config_data.get("local_weight", args.local_weight)),
        local_temperature=float(config_data.get("local_temperature", 0.07)),
        token_hidden_dim=int(config_data.get("token_hidden_dim", 256)),
        use_gate=bool(config_data.get("use_gate", True)),
        pooling=str(config_data.get("pooling", "max")),
        hard_margin=float(config_data.get("hard_margin", 0.2)),
        contrastive_temperature=float(config_data.get("contrastive_temperature", 0.07)),
    )
    model = KGLACModel(clip_model, config).to(device)
    state = checkpoint.get("alignment")
    if state is None:
        state = {k.replace("alignment.", "", 1): v for k, v in checkpoint["model"].items() if k.startswith("alignment.")}
    model.alignment.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def eval_kg_lac(model, preprocess, rows, prompts, device, args):
    all_scores = []
    token_chunks = []
    for start in range(0, len(prompts), args.candidate_chunk_size):
        token_chunks.append(clip.tokenize(prompts[start : start + args.candidate_chunk_size], truncate=True).to(device))

    for start in tqdm(range(0, len(rows), args.image_batch_size), desc="kg-lac image"):
        batch_rows = rows[start : start + args.image_batch_size]
        images = torch.stack([preprocess(Image.open(x["image"]).convert("RGB")) for x in batch_rows]).to(device)
        chunks = []
        for tokens in token_chunks:
            output = model(images, tokens)
            chunks.append(output.s_final.detach().float().cpu())
        all_scores.append(torch.cat(chunks, dim=1))
    return torch.cat(all_scores, dim=0)


def compute_metrics(scores, rows, pair_norm):
    labels = torch.tensor([int(x["label"]) for x in rows], dtype=torch.long)
    k = min(5, scores.shape[1])
    top = scores.topk(k, dim=1).indices.cpu()
    top1 = top[:, 0]

    attr_correct = 0
    obj_correct = 0
    attr_confusion = 0
    object_confusion = 0
    pair_confusion = 0
    for i, pred_idx in enumerate(top1.tolist()):
        gt_attr, gt_obj = parse_pair(pair_norm[int(labels[i])])
        pred_attr, pred_obj = parse_pair(pair_norm[pred_idx])
        same_attr = gt_attr == pred_attr
        same_obj = gt_obj == pred_obj
        attr_correct += int(same_attr)
        obj_correct += int(same_obj)
        attr_confusion += int(same_obj and not same_attr)
        object_confusion += int(same_attr and not same_obj)
        pair_confusion += int(not same_attr and not same_obj)

    n = max(1, len(rows))
    return {
        "num_samples": len(rows),
        "top1": float((top1 == labels).float().mean().item()),
        "top5": float(torch.tensor([labels[i].item() in top[i].tolist() for i in range(len(rows))]).float().mean().item()),
        "attr_acc_at_top1": attr_correct / n,
        "object_acc_at_top1": obj_correct / n,
        "top1_attr_confusion": attr_confusion / n,
        "top1_object_confusion": object_confusion / n,
        "top1_pair_confusion": pair_confusion / n,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate original CLIP or KG-LAC checkpoints on compositional datasets.")
    parser.add_argument("--dataset", choices=["MIT-States", "UT-Zappos50K", "C-GQA"], default="MIT-States")
    parser.add_argument("--data-root", default="/home/data")
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--model", default="ViT-B/32")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--image-batch-size", type=int, default=64)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--candidate-chunk-size", type=int, default=256)
    parser.add_argument("--local-weight", type=float, default=0.25)
    return parser.parse_args()


def main():
    args = parse_args()
    started = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, pairs, pair_norm, skipped = load_compositional(args.dataset, args.data_root, args.split)
    prompts = [make_prompt(x) for x in pairs]
    clip_model, preprocess = clip.load(args.model, device=device, jit=False)
    clip_model.eval()

    if args.checkpoint:
        model = load_kg_lac_checkpoint(clip_model, args.checkpoint, device, args)
        scores = eval_kg_lac(model, preprocess, rows, prompts, device, args)
        eval_type = "kg_lac"
    else:
        scores = eval_origin(clip_model, preprocess, rows, prompts, device, args)
        eval_type = "origin_clip"

    result = {
        "name": args.name or eval_type,
        "eval_type": eval_type,
        "dataset": args.dataset,
        "split": args.split,
        "model": args.model,
        "checkpoint": args.checkpoint,
        "device": device,
        "num_candidate_pairs": len(pairs),
        "skipped": skipped,
        "metrics": compute_metrics(scores, rows, pair_norm),
        "elapsed_sec": round(time.time() - started, 2),
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
