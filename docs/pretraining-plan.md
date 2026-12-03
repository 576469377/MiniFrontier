# 怎样选训练配方

想在个人机器上训练第一个模型，可以从 [MF1 的 CPU 图文示例](guides/learning-path.md) 或 [MiniInkling-2 的单卡文本训练](models/miniinkling2.md#用梯度累积训练-3303-万参数版)开始。下面列出六个较大模型的课程，便于理解配置里的阶段名和 token 预算。

<a id="models"></a>

## 一份检查点处在什么阶段？

| 模型 | 阶段与训练目标 |
|---|---|
| MiniKimi-K3 | K1 至 K4 逐步加入图像、较长的序列和高质量数据。K2 的预算为 1.2B CE token。 |
| MiniQwen4 | Q1、Q2 训练 dense 主干，Q3 单独训练索引器，Q4、Q5 切换到稀疏读取。 |
| MiniDeepSeek-V4 | D1、D2 训练基础表示，D3 学习检索，D4、D5 训练稀疏模型并冷却学习率。 |
| MiniFrontier1.0 / 1.1 | P0、P1 训练图文主干，随后训练索引器，P2、P3 继续训练。两版分别保存权重和优化器。 |
| MiniDeepSeek-V4.1 | 视觉课程先做图文对比，再用临时解码器学习自回归预测。把视觉塔接入稀疏主干后，联合训练的目标为 2.5B CE token。[视觉课程](guides/v41-vision-curriculum.md) |

CE token 只统计实际参与主预测损失的位置。索引器另按输入 token 计量。阶段预算表示计划消耗，要查一个检查点实际学了多少，看它保存的 step 和 token ledger。[策略配置](../configs/strategies) · [原始设计](training-strategies/README.md)

<a id="data"></a>

## 数据怎样进入一次更新？

分词后的样本带有角色、模态和监督位置。取一条样本，对照输入与标签，可以看到模型读了哪些位置、又在哪些位置预测下一个 token。[逐位置看训练样本](guides/learning-path.md#训练时究竟要预测哪些-token) · [语料组成与数据许可](guides/data-sources.md)

<a id="resources"></a>

## 在一张卡上恢复

训练前确定序列长度、每次更新的样本数和可用显存。MiniInkling-2 可以用梯度累积把同一批样本拆开计算，33.03M 版实测用一张 24 GiB RTX 3090 接续了三卡训练。各家训练器使用自己的阶段配置和检查点格式。[单卡实验](experiments/miniinkling2-training.md#3303-万参数版在一张-3090-上续训) · [保存与恢复](operations/experiment-management.md)

[2026 年 9 月的完整预算、资源和运行快照](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/pretraining-plan.md)
