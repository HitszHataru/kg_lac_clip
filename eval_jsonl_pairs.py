import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import clip
from kg_lac_clip import KGLACConfig, KGLACModel
from kg_lac_clip.data import JsonlPairClassificationDataset, collate_pair_classification


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-jsonl", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--model", default="ViT-B/32")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--candidate-chunk-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--local-weight", type=float, default=0.25)
    parser.add_argument("--pooling", choices=["max", "softmax"], default="max")
    parser.add_argument("--output-json", default=None)
    return parser.parse_args()


@torch.no_grad()
def score_candidate_sets(model, images, candidate_sets, device, candidate_chunk_size):
    scores = []
    for image, candidates in zip(images, candidate_sets):
        chunks = []
        for start in range(0, len(candidates), candidate_chunk_size):
            chunk = candidates[start : start + candidate_chunk_size]
            image_batch = image.unsqueeze(0).repeat(len(chunk), 1, 1, 1).to(device)
            tokens = clip.tokenize(chunk, truncate=True).to(device)
            output = model(image_batch, tokens)
            chunks.append(output.s_final.diag().detach().cpu())
        scores.append(torch.cat(chunks, dim=0))
    return scores


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    clip_model, preprocess = clip.load(args.model, device=device, jit=False)
    config = KGLACConfig(
        model_name=args.model,
        freeze_clip=True,
        local_weight=args.local_weight,
        pooling=args.pooling,
    )
    model = KGLACModel(clip_model, config).to(device)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        if "alignment" in ckpt:
            model.alignment.load_state_dict(ckpt["alignment"])
        else:
            model.load_state_dict(ckpt["model"])
    model.eval()

    dataset = JsonlPairClassificationDataset(args.data_jsonl, preprocess=preprocess, image_root=args.image_root)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_pair_classification,
    )

    total = 0
    top1 = 0
    top5 = 0
    records = []
    for batch in tqdm(loader, desc="eval pairs"):
        score_sets = score_candidate_sets(
            model,
            batch["images"],
            batch["candidates"],
            device,
            args.candidate_chunk_size,
        )
        labels = batch["labels"]
        for i, scores in enumerate(score_sets):
            order = torch.argsort(scores, descending=True)
            label = int(labels[i])
            pred = int(order[0])
            total += 1
            top1 += int(pred == label)
            top5 += int(label in order[: min(5, len(order))].tolist())
            records.append(
                {
                    "image": batch["image_paths"][i],
                    "label": label,
                    "pred": pred,
                    "top1": pred == label,
                    "scores": scores.tolist(),
                    "candidates": batch["candidates"][i],
                }
            )

    metrics = {
        "num_examples": total,
        "top1": top1 / max(1, total),
        "top5": top5 / max(1, total),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps({"metrics": metrics, "records": records}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
