import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import clip
from kg_lac_clip import KGLACConfig, KGLACModel
from kg_lac_clip.data import JsonlImageTextDataset, collate_image_text


def flatten_hard_negatives(batch):
    image_indices = []
    pos_texts = []
    neg_texts = []
    group_ids = []

    for row_idx, negatives in enumerate(batch["negative_texts"]):
        for neg in negatives:
            text = neg["text"] if isinstance(neg, dict) else str(neg)
            if not text:
                continue
            image_indices.append(row_idx)
            pos_texts.append(batch["texts"][row_idx])
            neg_texts.append(text)
            group_ids.append(row_idx)

    return image_indices, pos_texts, neg_texts, group_ids


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="ViT-B/32")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--local-weight", type=float, default=0.25)
    parser.add_argument("--hard-weight", type=float, default=0.5)
    parser.add_argument("--hard-margin", type=float, default=0.2)
    parser.add_argument("--hard-reduction", choices=["mean", "hardest", "mean_hardest"], default="mean_hardest")
    parser.add_argument("--freeze-clip", action="store_true", default=True)
    parser.add_argument("--unfreeze-clip", action="store_true")
    parser.add_argument("--pooling", choices=["max", "softmax"], default="max")
    parser.add_argument("--save-every", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "args.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")

    clip_model, preprocess = clip.load(args.model, device=device, jit=False)
    config = KGLACConfig(
        model_name=args.model,
        freeze_clip=args.freeze_clip and not args.unfreeze_clip,
        local_weight=args.local_weight,
        hard_margin=args.hard_margin,
        pooling=args.pooling,
    )
    model = KGLACModel(clip_model, config).to(device)
    model.train()

    dataset = JsonlImageTextDataset(args.train_jsonl, preprocess=preprocess, image_root=args.image_root)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_image_text,
        drop_last=True,
    )

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        running = 0.0
        steps = 0
        pbar = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}")
        for batch in pbar:
            images = batch["images"].to(device, non_blocking=True)
            tokens = clip.tokenize(batch["texts"], truncate=True).to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device == "cuda"):
                output = model(images, tokens)
                loss = model.contrastive_loss(output)

                hard_indices, pos_texts, neg_texts, group_ids = flatten_hard_negatives(batch)
                if hard_indices:
                    hard_index_tensor = torch.tensor(hard_indices, device=device, dtype=torch.long)
                    group_id_tensor = torch.tensor(group_ids, device=device, dtype=torch.long)
                    hard_images = images.index_select(0, hard_index_tensor)
                    pos_tokens = clip.tokenize(pos_texts, truncate=True).to(device)
                    neg_tokens = clip.tokenize(neg_texts, truncate=True).to(device)
                    hard_loss = model.multi_hard_negative_loss(
                        hard_images,
                        pos_tokens,
                        neg_tokens,
                        group_id_tensor,
                        reduction=args.hard_reduction,
                    )
                    loss = loss + args.hard_weight * hard_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running += float(loss.detach().cpu())
            steps += 1
            pbar.set_postfix(loss=running / max(1, steps))

        avg_loss = running / max(1, steps)
        state = {
            "epoch": epoch,
            "avg_loss": avg_loss,
            "config": vars(config),
            "model_name": args.model,
            "alignment": model.alignment.state_dict(),
        }
        if not config.freeze_clip:
            state["model"] = model.state_dict()
        if epoch % args.save_every == 0:
            torch.save(state, output_dir / f"epoch_{epoch}.pt")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(state, output_dir / "best.pt")

    print(json.dumps({"best_loss": best_loss, "output_dir": str(output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
