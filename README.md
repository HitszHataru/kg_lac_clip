# KG-LAC CLIP 改进模型原型

本目录是独立于原始 `origin_CLIP` 的改进模型代码，用于实现前面方案中的 **Keyword-Guided Local Alignment Calibration for CLIP**。当前版本的目标不是重新训练 CLIP，而是在冻结或部分冻结 CLIP 双塔主体的基础上，增加一个轻量的局部对齐校准模块。

## 1. 当前实现内容

核心思路：

```text
Frozen CLIP backbone
+ image patch tokens
+ text token features
+ text token weighting
+ patch-token local alignment
+ gated local residual calibration
```

模型最终分数：

```text
s_global = cos(z_image, z_text)
s_local  = sum_j beta_j * max_i cos(v_i, h_j)
s_final  = s_global + lambda * gamma * s_local
```

其中：

- `z_image` / `z_text` 是原始 CLIP 双塔输出的全局 embedding。
- `v_i` 是图像 patch token embedding。
- `h_j` 是文本 token embedding。
- `beta_j` 是文本 token 权重，由轻量 MLP 预测。
- `gamma` 是可选 gated calibration，用于控制局部分数对全局分数的影响。

## 2. 目录结构

```text
kg_lac_clip/
  README.md
  requirements.txt
  train.py
  eval_jsonl_pairs.py
  scripts/
    smoke_test.py
  kg_lac_clip/
    __init__.py
    config.py
    clip_extractor.py
    data.py
    kg_lac.py
```

## 3. 环境依赖

该代码默认使用 OpenAI CLIP 包，与前面部署的 `origin_CLIP` 环境兼容。

```bash
pip install -r requirements.txt
```

如果远程环境已经在 `/home/wyt/origin_CLIP` 中安装过 OpenAI CLIP，则可以优先直接使用该环境。

## 4. 快速 smoke test

在远程服务器中可以先运行：

```bash
cd /home/wyt/kg_lac_clip
/home/wyt/mamba_envs/clip/bin/python scripts/smoke_test.py --model ViT-B/32
```

如果输出中出现 `s_final`、`s_global`、`s_local` 的矩阵形状，说明模型前向流程已经跑通。

## 5. 训练数据格式

当前训练脚本先支持通用 JSONL 图文对格式，每一行是一条样本：

```json
{"image": "/home/data/example/0001.jpg", "text": "a red bird sitting on a branch"}
```

可选 hard negative 字段：

```json
{"image": "/home/data/example/0001.jpg", "text": "a red bird sitting on a branch", "hard_texts": ["a blue bird sitting on a branch"]}
```

训练命令示例：

```bash
cd /home/wyt/kg_lac_clip
CUDA_VISIBLE_DEVICES=0 /home/wyt/mamba_envs/clip/bin/python train.py \
  --train-jsonl /home/data/kg_lac_train.jsonl \
  --output-dir /home/wyt/kg_lac_clip/outputs/vit_b32_debug \
  --model ViT-B/32 \
  --batch-size 32 \
  --epochs 3 \
  --lr 1e-4 \
  --freeze-clip
```

第一阶段建议保持 `--freeze-clip`，只训练局部对齐头。

默认行为也是冻结 CLIP。如果后续要做小学习率的端到端微调，可以显式增加：

```bash
--unfreeze-clip
```

## 6. 通用 pair classification 评测格式

`eval_jsonl_pairs.py` 支持一张图对应多个候选文本的 pair classification，用于先适配 MIT-States、UT-Zappos、C-GQA 这类组合分类任务。

每行格式：

```json
{
  "image": "/home/data/example/0001.jpg",
  "candidates": ["a red bird", "a blue bird", "a green car"],
  "label": 0
}
```

评测命令：

```bash
CUDA_VISIBLE_DEVICES=0 /home/wyt/mamba_envs/clip/bin/python eval_jsonl_pairs.py \
  --data-jsonl /home/data/kg_lac_pairs_test.jsonl \
  --checkpoint /home/wyt/kg_lac_clip/outputs/vit_b32_debug/best.pt \
  --model ViT-B/32 \
  --batch-size 64 \
  --candidate-chunk-size 256
```

## 7. 后续适配计划

当前代码是方法原型层，下一步建议按如下顺序推进：

1. 先用少量 JSONL 样本做 smoke training，确认 loss 能下降。
2. 从 MIT-States / UT-Zappos / C-GQA 构建统一 pair JSONL。
3. 在冻结 `ViT-B/32` 下训练局部对齐头，和原始 CLIP baseline 对比。
4. 切到 `ViT-B/16`，验证 patch 更细时局部校准是否更有效。
5. 最后只做 `ViT-L/14` 推理或少量训练验证，作为泛化实验。

## 8. 设计边界

当前第一版刻意保持轻量：

- 不修改 OpenAI CLIP 原始源码。
- 不引入重型 cross-attention 编码器。
- 不从零训练双塔。
- 默认冻结 CLIP，只训练 `LocalAlignmentHead` 和 gate。
- hard negative 先通过输入数据提供，后续再增加自动替换属性/数量词的生成器。

这样能最大限度降低资源占用和调试风险，同时保留论文实验中需要的可解释模块和消融空间。
