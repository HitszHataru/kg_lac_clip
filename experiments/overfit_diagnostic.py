import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXPERIMENT_DIR))

import clip
from kg_lac_clip import KGLACConfig, KGLACModel
from small_sample_compare import (
    build_hard_negative_map,
    eval_kg_lac,
    eval_origin_clip,
    load_compositional,
    make_prompt,
    train_kg_lac,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["MIT-States", "UT-Zappos50K", "C-GQA"], default="MIT-States")
    parser.add_argument("--model", default="ViT-B/32")
    parser.add_argument("--train-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--local-weight", type=float, default=0.5)
    parser.add_argument("--hard-weight", type=float, default=0.5)
    parser.add_argument("--hard-reduction", choices=["mean", "hardest", "mean_hardest"], default="mean_hardest")
    parser.add_argument("--max-negatives", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-batch-size", type=int, default=64)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--candidate-chunk-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--output-dir", default="/home/wyt/kg_lac_clip/outputs/overfit_diagnostic")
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
    random.shuffle(train_rows)
    train_rows = train_rows[: args.train_size]
    prompts = [make_prompt(x) for x in pairs]
    hard_map = build_hard_negative_map(pairs, max_negatives=args.max_negatives)

    clip_model, preprocess = clip.load(args.model, device=device, jit=False)
    clip_model.eval()

    started = time.time()
    origin_train = eval_origin_clip(clip_model, preprocess, train_rows, prompts, pair_norm, device, args)

    config = KGLACConfig(
        model_name=args.model,
        freeze_clip=True,
        local_weight=args.local_weight,
        hard_margin=0.2,
        pooling="max",
    )
    kg_model = KGLACModel(clip_model, config).to(device)

    untrained_train = eval_kg_lac(kg_model, preprocess, train_rows, prompts, pair_norm, device, args)
    losses = train_kg_lac(kg_model, preprocess, train_rows, hard_map, device, args)
    trained_train = eval_kg_lac(kg_model, preprocess, train_rows, prompts, pair_norm, device, args)

    result = {
        "experiment": "overfit_diagnostic",
        "dataset": args.dataset,
        "model": args.model,
        "device": device,
        "seed": args.seed,
        "train_size": len(train_rows),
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
        "metrics_on_training_set": {
            "origin_clip": origin_train,
            "kg_lac_untrained": untrained_train,
            "kg_lac_trained": trained_train,
        },
        "elapsed_sec": round(time.time() - started, 2),
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = (
        f"{args.dataset.lower().replace('-', '_')}_{args.model.replace('/', '_')}"
        f"_train{len(train_rows)}_ep{args.epochs}_lw{args.local_weight}_overfit.json"
    )
    out_path = out_dir / out_name
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"saved={out_path}")


if __name__ == "__main__":
    main()
