# 在 CPU 上训练三个微型文本模型

这项实验使用同一组整数加法题，分别运行 MiniKimi-K3、MiniQwen4 和 MiniDeepSeek-V4。每个模型先做文本预训练，在第 4 步保存并恢复，再用问答格式微调。安装依赖后，整个过程可以离线完成。[安装指南](installation.md)

## 运行示例

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MINIFRONTIER_MIN_FREE_GIB=1 \
  uv run minifrontier quickstart --model all --device cpu --output outputs/quickstart-cpu
```

输出目录使用新路径。只想观察一种架构时，将 `all` 换成 `minikimik3`、`miniqwen4` 或 `minideepseekv4`。例如，DeepSeek-V4 的运行报告在 `outputs/quickstart-cpu/minideepseekv4/report.json`。打开报告可核对三个字段。

| 字段 | 默认运行的结果 |
|---|---|
| `pause_step` 和 `resume_executed` | 分别为 `4` 和 `true` |
| `final_pretrain.state` 和 `final_sft.state` | 两个阶段均为 `complete`，各执行 8 次更新 |
| `prompt` 和 `generation` | 用最后的 SFT 权重对留出问题生成的实际回答 |

## 从自己的检查点生成

```bash
uv run minifrontier generate \
  --checkpoint outputs/quickstart-cpu/minideepseekv4/sft/model.pt \
  --prompt 'What is 10 + 2?' --max-new-tokens 12 --temperature 0 --device cpu
```

`pretrain/checkpoint.pt` 保留可恢复的训练状态，`sft/model.pt` 是这条生成命令使用的权重。一次 CPU 运行中，留出题 `What is 10 + 2?` 得到 MiniQwen4 的回答 `8`，其余两种模型的解码文本为空。需要比较不同保存点时，在[工作台](demo-experiments.md)中使用实验筛选范围。

## 数据和训练设置

示例枚举 112 道题，每道题分别写成预训练与 SFT 样本。训练、验证、测试各有 80、16、16 题，按左操作数分组，两种格式沿用同一划分。分词器只读取训练集。验证在每两次更新后进行，覆盖该阶段的完整验证集。

每个模型的序列长度为 64，batch 为 2，随机种子为 42，优化器为 AdamW，学习率为 0.001。生成的 `config.json` 给出实际模型尺寸，`data/encoded/manifest.json` 保存划分和词表信息。评估算术泛化还需要在独立题集上给回答打分。[示例实现](../../minifrontier/commands/quickstart.py)

## 改用一张显卡

```bash
uv sync --locked --extra training
CUDA_VISIBLE_DEVICES=0 MINIFRONTIER_MIN_FREE_GIB=1 \
  uv run minifrontier quickstart --model all --device cuda:0 --output outputs/quickstart-cuda
```

三个模型依次使用所选设备。MF1 的教学模型有独立的[图文示例](minifrontier1.md#离线最小示例)，DeepSeek-V4.1 的图文主干使用[视觉课程](v41-vision-curriculum.md)。
