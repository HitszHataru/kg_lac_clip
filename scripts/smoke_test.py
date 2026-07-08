import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import clip
from kg_lac_clip import KGLACConfig, KGLACModel


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B/32")
    parser.add_argument("--batch-size", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, preprocess = clip.load(args.model, device=device, jit=False)
    model = KGLACModel(
        clip_model,
        KGLACConfig(model_name=args.model, freeze_clip=True, local_weight=0.25),
    ).to(device)
    model.eval()

    images = torch.randn(args.batch_size, 3, 224, 224, device=device)
    texts = [
        "a red bird sitting on a branch",
        "a blue car parked on the street",
    ][: args.batch_size]
    tokens = clip.tokenize(texts, truncate=True).to(device)

    with torch.no_grad():
        output = model(images, tokens)

    print(
        {
            "device": device,
            "s_final": tuple(output.s_final.shape),
            "s_global": tuple(output.s_global.shape),
            "s_local": tuple(output.s_local.shape),
            "token_weights": tuple(output.token_weights.shape),
            "gate": None if output.gate is None else tuple(output.gate.shape),
        }
    )


if __name__ == "__main__":
    main()
