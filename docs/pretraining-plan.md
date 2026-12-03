# 基础预训练课程

训练阶段决定本次更新哪些参数、读哪类样本、按什么单位计量。个人短训练可以从 [MF1 的 CPU 示例](guides/learning-path.md)或 [MiniInkling-2 的单卡配方](guides/miniinkling2.md)开始。下面的阶段名用于识别研究配置和已有检查点。

<a id="models"></a>

## 各模型的阶段

| 模型 | 基础预训练顺序 | 配方 |
|---|---|---|
| MiniKimi-K3 | K1 至 K4 逐步调整序列长度、文本与视觉样本的配比，最后用高质量数据冷却学习率 | [Kimi 阶段表](../configs/strategies/minikimik3-plan.json) |
| MiniQwen4 | Q1、Q2 训练主干，Q3 单独训练索引器，Q4、Q5 使用稀疏检索 | [Qwen 阶段表](../configs/strategies/miniqwen4-plan.json) |
| MiniDeepSeek-V4 | D1、D2 训练主干，D3 训练索引器，D4、D5 用稀疏注意力继续训练 | [V4 阶段表](../configs/strategies/minideepseekv4-plan.json) |
| MiniDeepSeek-V4.1 | 文本主干从 D1 到 D4 直接使用稀疏注意力。图文配方另有对比学习、临时解码器和主干联合训练三个步骤 | [文本配方](../configs/strategies/minideepseekv41-plan.json) · [视觉课程](guides/v41-vision-curriculum.md) |
| MiniFrontier1.0 / 1.1 | P0、P1 训练图文主干，indexer 学习检索，P2、P3 继续训练稀疏主干。两个版本分别初始化并保存权重 | [MF1 配方](../configs/minifrontier1) · [两版模型的阶段定义](../minifrontier/training/minifrontier1_strategy.py) |

<a id="data"></a>

## 如何读预算

同一批样本有两个常用计数。`input_tokens` 计量模型处理的输入，`ce_tokens` 计量对主语言预测损失有贡献的位置。例如图文问答可以把问题和图片作为上下文，只在助手回答及结束标记上计算语言损失。读取了多少输入、产生多少个训练目标，取决于样本长度和标签掩码。[逐位置查看输入与标签](guides/learning-path.md#训练时究竟要预测哪些-token)

MF1 的 P0 配方给出 2 亿个 CE token 的目标，索引器阶段给出 4,000 万个输入 token 的目标。两者分别记账。运行目录中的 `status.json` 记录检查点已达到的步数和相应计数。[P0 配方](../configs/minifrontier1/p0.json) · [索引器配方](../configs/minifrontier1/indexer.json) · [数据来源与处理](guides/data-sources.md)

<a id="resources"></a>

## 阶段转换与断点恢复

同一阶段中断时，用 `--resume` 读取完整检查点，接续优化器、数据位置和随机状态。进入下一阶段时，按目标课程选择前驱权重与初始化方式。例如，MF1 从 P1 进入 indexer 后会更换训练目标和可更新参数。[来源模型训练](guides/training.md) · [MF1 训练](guides/minifrontier1.md)

单卡显存还取决于微批量和序列长度。在 33.03M 参数的 MiniInkling-2 实验中，48 条长度为 256 的序列分成三个微批，在一张 24 GiB 显卡上仍能完成同一全局批量的更新。[单卡测量](experiments/miniinkling2-training.md#3303-万参数版在一张-3090-上续训) · [训练进度与检查点](operations/experiment-management.md)

[原始技术方案与版本](training-strategies/README.md) · [2026 年 9 月的完整预算表](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/pretraining-plan.md)
