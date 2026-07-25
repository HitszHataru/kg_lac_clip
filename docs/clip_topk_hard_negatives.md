# CLIP Top-K Hard Negative Mining

This branch builds KG-LAC hard-negative training data from original CLIP top-k outputs.

## Rationale

Original CLIP is usually reliable on coarse semantic matching, but weak on fine-grained attribute-object binding. If CLIP ranks an incorrect but similar candidate near the top, that candidate is a useful hard negative for KG-LAC.

Example:

```text
image: red car
ground truth: a photo of red car
CLIP top-k:
  1. a photo of red car
  2. a photo of green car
  3. a photo of red bus
  4. a photo of blue car
```

The wrong top-k candidates become hard negatives:

```text
green car: same object, different attribute
red bus: same attribute, different object
blue car: same object, different attribute
```

## First Dataset

The recommended first dataset is `MIT-States` because it has explicit attribute-object labels and is already available in the remote environment.

The script also supports:

```text
MIT-States
UT-Zappos50K
C-GQA
```

## Avoiding Leakage

Use `--split train` when creating training data.

Use `--split test` only for error analysis. Training on test split top-k samples would leak evaluation data into the training set.

## Generate Top-K And Training JSONL

```bash
python scripts/mine_clip_topk_hard_negatives.py \
  --dataset MIT-States \
  --split train \
  --model ViT-B/32 \
  --top-k 10 \
  --max-negatives 5 \
  --topk-jsonl data/topk_hn/mit_states_train_top10.jsonl \
  --output-jsonl data/topk_hn/mit_states_train_top10_hn.jsonl \
  --stats-json data/topk_hn/mit_states_train_top10_stats.json
```

For a small debug run:

```bash
python scripts/mine_clip_topk_hard_negatives.py \
  --dataset MIT-States \
  --split train \
  --model ViT-B/32 \
  --top-k 10 \
  --max-negatives 5 \
  --max-samples 256 \
  --topk-jsonl data/topk_hn/mit_states_train256_top10.jsonl \
  --output-jsonl data/topk_hn/mit_states_train256_top10_hn.jsonl \
  --stats-json data/topk_hn/mit_states_train256_top10_stats.json
```

## Output Format

Each output row is compatible with `train.py`:

```json
{
  "image": "/home/data/MIT-States/images/example.jpg",
  "text": "a photo of red car",
  "meta": {
    "dataset": "MIT-States",
    "split": "train",
    "pair": "red car",
    "attr": "red",
    "obj": "car",
    "top1_correct": true,
    "mining_model": "ViT-B/32"
  },
  "negative_texts": [
    {
      "text": "a photo of green car",
      "type": "clip_topk_attr_confusion",
      "source": "origin_clip_topk_mining",
      "origin_clip_rank": 2,
      "origin_clip_score": 0.271,
      "same_attr": false,
      "same_object": true
    }
  ]
}
```

Negative types:

```text
clip_topk_attr_confusion    same object, different attribute
clip_topk_object_confusion  same attribute, different object
clip_topk_pair_confusion    both attribute and object differ
unknown_topk_negative       parsing fallback
```

## Training

```bash
python train.py \
  --train-jsonl data/topk_hn/mit_states_train_top10_hn.jsonl \
  --output-dir outputs/vit_b32_topk_hn \
  --model ViT-B/32 \
  --batch-size 32 \
  --epochs 3 \
  --lr 1e-4 \
  --hard-weight 0.5 \
  --hard-reduction mean_hardest \
  --freeze-clip
```

## Notes

This method is model-aware: it mines what original CLIP currently confuses. It should be complementary to closed-loop keyword replacement and image-editing hard negatives.

The main risk is false negatives. A wrong top-k text can still partially describe the image. For this reason, the script records rank, score, and confusion type so the generated data can be filtered or audited later.
