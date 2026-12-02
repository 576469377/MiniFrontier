# MiniInkling-2 训练记录 · 2026-12-03

本轮优先训练共享中间层的 MiniInkling-2。训练使用两张与推理服务共用的 RTX 3090，开始时每张剩余约 2.4 GiB。训练文件、最新权重和优化器保存在独立的运行目录。已完成的四色识别、图像对调和历史短答诊断保留原始数据，本轮没有续跑。

## 文本数据与滚动恢复

从项目归档的双语预训练语料继承原始分组，按样本 ID 排序选取 3,000 篇英文和 1,000 篇中文训练文档，另取 120 篇英文和 40 篇中文验证文档。每篇最多保留 8,192 个字符。4,096 词表的 BPE 仅在训练集拟合，训练、验证分别编码出 5,436,423 和 224,799 个 token。重新运行数据准备命令后，两份二进制数据与分词器逐文件具有相同的 SHA-256。公开示例使用另一份语料。[数据准备](../../minifrontier/data/miniinkling2.py) · [个人机器复现指南](../models/miniinkling2.md)

准备本轮语料的命令如下，`$CORPUS` 指向含 `corpus.sqlite`、`source_allowlist.json` 与 `corpus-manifest.json` 的归档。

```bash
uv run minifrontier inkling2 prepare --corpus-root "$CORPUS" --output outputs/inkling/data
```

`latest.pt` 保存模型、优化器、数据游标、训练计数和各进程的随机状态。小模型在双卡运行中从已保存的第 10 步继续。另用 CPU 比较相同数据与种子的连续训练和中断恢复，逐张量核对模型、优化器与随机状态。

## 教学版在两张 3090 上的训练

用 4 个物理层、3 圈的教学配置从随机权重训练，每个 token 共经过 8 次层调用。两张卡分别读入 4 条长度为 128 的序列，每步预测 1,016 个位置。241 的训练环境为 PyTorch 2.10.0+cu128。训练使用 BF16 混合精度、AdamW、固定学习率 0.0005 和权重衰减 0.01。固定 32 个验证序列，共 4,064 个预测位置，记录逐 token 平均负对数似然（NLL）。

| 独立参数 | 更新步数 | 累计预测位置 | 初始验证 NLL | 最终验证 NLL |
|---:|---:|---:|---:|---:|
| 1,589,952 | 2,048 | 2,080,768 | 8.3418 | 4.7605 |

![教学版在固定验证样本上的 NLL，初始为 8.342，第 500 步为 5.874，第 2,048 步为 4.761](miniinkling2/validation-loss.png)

从第 10 步恢复到第 2,048 步耗时约 12 分钟。初次训练、恢复使用相同的双卡拓扑。在仓库根目录，以下命令可以重现两段训练。每个阶段结束时也会保存一次。重新训练可使用仓库锁定的依赖；从这次已有的权重精确续训时，训练器还会核对记录中的 PyTorch 版本。

```bash
inkling_train() {
  CUDA_VISIBLE_DEVICES=2,3 uv run torchrun --standalone --nproc-per-node=2 \
    -m minifrontier.training.miniinkling2 --config configs/miniinkling2-teaching.json \
    --data outputs/inkling/data --output outputs/inkling/teaching --device cuda \
    --precision bf16 --batch-size 4 --sequence-length 128 --checkpoint-every 250 "$@"
}
inkling_train --steps 10
inkling_train --steps 2048 --resume
```

## 两个外部评测

教学版在同一份完整英语测试材料上比较 seed 42 的随机权重与第 2,048 步的权重。两次评分均使用三圈、同一分词器、CPU FP32。WikiText-2 采用官方 raw-v1 测试集，共 465,517 个 BPE token，按 1,296,370 个 UTF-8 字节归一化。BLiMP 使用全部 67 个语法范式，正确句分数必须严格高于错误句。完整评分协议、数据版本和各范式结果见[评测明细](miniinkling2-benchmarks.json)。

| 教学版测量 | 随机初始化 | 训练后 |
|---|---:|---:|
| WikiText-2 bits/byte ↓ | 4.3235 | 2.7266 |
| WikiText-2 困惑度，同一分词器 ↓ | 4,211.09 | 193.09 |
| BLiMP 正确率 ↑ | 33,513 / 67,000（50.02%）| 34,702 / 67,000（51.79%）|
| 限定词与名词一致，1,000 对 ↑ | 51.5% | 63.8% |
| 关系从句干扰下的主谓一致，1,000 对 ↑ | 53.1% | 32.3% |

外部文本损失明显下降，语法任务上的收益较小且不均匀。完整 67 个范式中有 43 个改善、24 个下降。预先选定的两项一致性任务合计，随机权重为 52.30%，训练后三圈为 48.05%。在同一训练终点仅将推理改成一圈，得分为 43.70%。这个对照测量固定三圈训练的权重在改变推理圈数后的表现；要比较不同训练结构，还需分别训练并控制预算。

训练文档命中五对 BLiMP 样本中的至少一个完整句子。去掉五对后，正确率从 50.017% 变为 51.795%。对 WikiText 至少八词的 1,931 条完整测试行也做了归一化匹配，训练和验证文档均为零命中。短片段重合仍有可能。[BLiMP 数据](https://github.com/alexwarstadt/blimp) · [WikiText-2 数据](https://huggingface.co/datasets/Salesforce/wikitext)

## 原有六个基座

表中步数来自最后一个实际保存的恢复点。显存来自该阶段的训练记录。时点属于 11 月的训练存档，12 月 3 日检查时六条主训练均已停止。保留原恢复点可以继续相同课程。

| 模型与阶段 | 已保存步数 | 累计受监督 token | 原运行显存峰值 |
|---|---:|---:|---:|
| MiniKimi-K3 · K2 | 2,300 | 69,252,208 | 8,939 MiB |
| MiniQwen4 · Q1 | 12,600 | 194,353,876 | 9,106 MiB |
| MiniDeepSeek-V4 · D1 | 5,900 | 194,492,733 | 8,650 MiB |
| MiniDeepSeek-V4.1 · joint | 5,400 | 33,493,525 | 9,846 MiB |
| MiniFrontier 1.0 · P0 | 14,300 | 189,255,082 | 7.28 GiB |
| MiniFrontier 1.1 · P0 | 11,200 | 148,200,928 | 5.10 GiB |

显存最省的 MF1.1 仍有约 804 MiB 的 FP32 权重和 806 MiB 的优化器张量，之后还要容纳梯度、激活和 CUDA 上下文。普通 DDP 会在每张卡上复制模型。V4.1 的临时视觉解码器阶段曾在约 1.8 GiB 下训练，已完成计划中的 7,929 步；下一阶段使用上表的联合训练配置。本轮把剩余显存用于新模型，六个主训练保留已有进度。[原视觉课程](../guides/v41-vision-curriculum.md) · [已有能力对照](../guides/learning-path.md)
