# Image Editing Hard Negatives

This branch prepares hard-negative training data from image editing datasets.

## Rationale

An image editing sample usually contains two visually similar images:

```text
source image  -> edited image
source text   -> edited text
edit instruction
```

This is useful for KG-LAC because the two images differ only in a local object, attribute, state, or relation. The edited caption is therefore a natural hard negative for the source image, and the source caption is a natural hard negative for the edited image.

For a complete paired edit sample, the converter writes two KG-LAC rows:

```text
source image, source caption, hard negative = edited caption
edited image, edited caption, hard negative = source caption
```

This forms a closed visual-textual loop instead of using a negative text with no positive image support.

## Dataset Candidates

| Preset | Dataset | Direct Training Use | Reason |
| --- | --- | --- | --- |
| `instructpix2pix_clip_filtered` | `timbrooks/instructpix2pix-clip-filtered` | Recommended | Has original image, edited image, original prompt, edited prompt, and edit instruction. |
| `magicbrush` | `osunlp/MagicBrush` | Needs captions first | High-quality real edits, but public rows are mainly source image, target image, and edit instruction. |
| `emu_edit` | `facebook/emu_edit_test_set` | Partial | Has input/output captions, but target edited images may not be available in the public test set. |
| `instructpix2pix_1000` | `fusing/instructpix2pix-1000-samples` | Smoke only | Small and convenient, but often lacks before/after descriptive captions. |

The current recommended first experiment is:

```text
instructpix2pix_clip_filtered
```

Use a small subset first, because the full dataset is large.

## Unified Output Format

The output JSONL is compatible with `train.py`:

```json
{
  "id": "sample_000001::source",
  "image": "instructpix2pix_clip_filtered/sample_000001_source.jpg",
  "text": "a red car on the road",
  "meta": {
    "dataset": "timbrooks/instructpix2pix-clip-filtered",
    "dataset_key": "instructpix2pix_clip_filtered",
    "edit_pair_id": "sample_000001",
    "role": "source",
    "edit_instruction": "make the car green"
  },
  "negative_texts": [
    {
      "text": "a green car on the road",
      "type": "edit_target_caption_negative",
      "source": "edit_pair_source_vs_target_caption",
      "edit_pair_id": "sample_000001",
      "edit_instruction": "make the car green",
      "paired_image": "instructpix2pix_clip_filtered/sample_000001_edited.jpg"
    }
  ]
}
```

The paired edited row is:

```json
{
  "image": "instructpix2pix_clip_filtered/sample_000001_edited.jpg",
  "text": "a green car on the road",
  "negative_texts": [
    {
      "text": "a red car on the road",
      "type": "edit_source_caption_negative",
      "source": "edit_pair_target_vs_source_caption"
    }
  ]
}
```

## Download And Convert

Install optional dependencies:

```bash
pip install datasets huggingface_hub
```

Small first run:

```bash
python scripts/prepare_edit_hard_negatives.py \
  --preset instructpix2pix_clip_filtered \
  --split train \
  --streaming \
  --shuffle \
  --max-samples 200 \
  --image-root data/edit_hn/images \
  --output-jsonl data/edit_hn/instructpix2pix_200.jsonl \
  --stats-json data/edit_hn/instructpix2pix_200_stats.json
```

Then train:

```bash
python train.py \
  --train-jsonl data/edit_hn/instructpix2pix_200.jsonl \
  --image-root data/edit_hn/images \
  --output-dir outputs/vit_b32_edit_hn_debug \
  --model ViT-B/32 \
  --batch-size 16 \
  --epochs 3 \
  --lr 1e-4 \
  --hard-weight 0.5 \
  --hard-reduction mean_hardest \
  --freeze-clip
```

## Notes

This branch intentionally keeps the converter conservative:

- Rows without both before/after captions are skipped by default.
- Rows without both source/edited images are skipped when `--paired-only` is enabled.
- Captionless edit datasets should not be treated as clean CLIP-caption training data unless captions are generated and checked.

This avoids the failure mode where a text concept is used only as a negative and never appears with a positive image.
