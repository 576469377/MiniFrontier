# 实验结果

## 同一组层多走两圈，模型学到了什么？

两份 159 万参数的 MiniInkling-2 从相同初始权重出发，都预测了约 208 万个位置。单圈时每个词经过四次层计算，三圈时经过八次。多算两圈后，完整 WikiText-2 上的文本预测成本从 2.739 降到 2.727 bits/byte，完整 BLiMP 上的英语语法偏好准确率从 52.59% 降到 51.79%。这一组比较只用了一颗随机种子。[配对实验、曲线与复现方式](experiments/miniinkling2-training.md#同样的数据训练一圈还是三圈)

![同一更新步数的单圈与三圈模型在留出数据上的损失差。](experiments/miniinkling2/loop-loss-difference.png)

| 想复核的问题 | 实验与记录 |
|---|---|
| 一张 3090 能否接续 3,303 万参数模型的训练？ | [从三卡第 128 步到单卡第 256 步](experiments/miniinkling2-training.md#3303-万参数版在一张-3090-上续训) · [显存与基准原始计数](experiments/miniinkling2/flagship-256.json) |
| 中文句法有哪些提高或退步？ | [SLING 普通话最小句对、分项得分与语料重叠检查](experiments/miniinkling2-chinese.md) |
| 换图时，答案会不会跟着变？ | [MiniDeepSeek-V4.1 的图像对照](guides/learning-path.md#看图时模型用了什么) |
| 自己怎样验证一次训练或恢复？ | [MiniInkling-2 个人训练](models/miniinkling2.md) · [MF1 图文训练与生成](guides/learning-path.md) |

## 运行与复现

MiniInkling-2 把模型、优化器和样本游标滚动写入 `latest.pt`，`status.json` 记录步数、参与预测的位置数和各次验证损失。其他模型的检查点格式及恢复要求见[训练指南](guides/training.md)和[MF1 操作指南](guides/minifrontier1.md)。本地训练原件位于 `outputs/`。

查阅旧批次实验、固定检查点诊断、六模型阶段快照和历史调度时，从[历史档案](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/archive/README.md)进入。原始训练方案继续以固定路径和版本提供给训练器。[策略与检验规则](training-strategies/README.md)
