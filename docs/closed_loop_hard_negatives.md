# Closed-Loop Hard Negatives

This note documents the first hard-negative direction for KG-LAC: explainable keyword replacement with positive support inside the training set.

## Goal

The generated negative text should not be an isolated synthetic sentence. It should come from another real positive sample in the same training set.

Example:

```text
current positive: image_i, "a photo of red car"
hard negatives:
  "a photo of green car"  from another positive sample image_j
  "a photo of red bus"    from another positive sample image_k
```

This forms a closed loop:

```text
red car image   should match red car,   not green car
green car image should match green car, not red car
```

The goal is to avoid training a token such as `green` only as a negative concept without any positive visual support.

## Supported Training Format

`train.py` now supports multiple hard negatives per row.

```json
{
  "image": "images/000001.jpg",
  "text": "a photo of red car",
  "negative_texts": [
    {
      "text": "a photo of green car",
      "type": "attr_replace",
      "source": "closed_loop_same_object_diff_attr",
      "changed_from": "red",
      "changed_to": "green",
      "matched_positive_id": "row_000002"
    },
    {
      "text": "a photo of red bus",
      "type": "object_replace",
      "source": "closed_loop_same_attr_diff_object",
      "changed_from": "car",
      "changed_to": "bus",
      "matched_positive_id": "row_000003"
    }
  ]
}
```

The loader remains backward-compatible with:

```json
{"image": "images/000001.jpg", "text": "a photo of red car", "hard_texts": ["a photo of green car"]}
```

## Generator

Use:

```bash
python scripts/build_closed_loop_hard_negatives.py \
  --input-jsonl /path/to/train_base.jsonl \
  --output-jsonl /path/to/train_closed_loop_hn.jsonl \
  --stats-json /path/to/train_closed_loop_hn_stats.json \
  --max-negatives 4 \
  --max-attr-negatives 2 \
  --max-object-negatives 2 \
  --min-pair-support 1 \
  --seed 42
```

Input rows should contain:

```json
{"image": "...", "text": "a photo of red car", "attr": "red", "obj": "car"}
```

The script also accepts nested metadata:

```json
{"image": "...", "text": "...", "meta": {"attribute": "red", "object": "car"}}
```

For simple template data only, `--infer-last-two` can infer the last two keywords from `text`, but this should be used cautiously because complex captions may not follow an attribute-object pattern.

Use `--template` when all output negatives should follow a fixed prompt form:

```bash
--template "a photo of {attr} {object}"
```

Without `--template`, the negative text is copied from the matched positive sample.

## Training

The multi-negative ranking loss supports three reductions:

```text
mean          average all negative margins
hardest       use the highest-violating negative per positive sample
mean_hardest  average mean and hardest losses
```

Recommended default:

```bash
python train.py \
  --train-jsonl /path/to/train_closed_loop_hn.jsonl \
  --image-root /path/to/images \
  --output-dir outputs/vit_b32_closed_loop_hn \
  --model ViT-B/32 \
  --batch-size 32 \
  --epochs 3 \
  --lr 1e-4 \
  --hard-weight 0.5 \
  --hard-reduction mean_hardest \
  --freeze-clip
```

## Current Scope

This branch does not generate new concepts with an LLM. It only selects negatives from positive samples that already exist in the training data. The method is intentionally conservative so that hard negatives are explainable and have positive visual support elsewhere in the dataset.
