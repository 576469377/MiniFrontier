# MiniFrontier 文档

首次使用可以从 [MF1.0 的 CPU 示例](../README.md#快速开始)开始。已有训练经验，可以直接选择模型配置或查阅数据格式。

## 操作指南

| 任务 | 入口 |
|---|---|
| 安装项目与可选依赖 | [环境与安装](guides/installation.md) |
| 从图文样本训练 MF1，并用检查点生成回答 | [MF1 训练与推理](guides/minifrontier1.md) |
| 用个人显卡训练循环语言模型 | [MiniInkling-2 的数据准备、训练与恢复](guides/miniinkling2.md#在个人机器上训练) |
| 运行 Kimi、Qwen、DeepSeek-V4 的教学配置 | [来源模型快速开始](guides/quickstart.md) |
| 接入自己的数据并组织多阶段训练 | [语料与数据格式](guides/data-sources.md) · [预训练阶段](pretraining-plan.md) · [操作指南目录](guides/README.md) |
| 查看训练进度或比较两个检查点的输出 | [本地运行与恢复](operations/experiment-management.md) · [检查点工作台](guides/demo-experiments.md) |

<a id="模型结构与阅读顺序"></a>

## 模型参考

| 架构 | 模型说明 |
|---|---|
| 图文解码与多路残差 | [MiniFrontier1.0](models/minifrontier1.md) · [MiniFrontier1.1](models/minifrontier11.md) |
| 循环深度与权重共享 | [MiniInkling-2](models/miniinkling2.md) |
| 递推注意力与专家路由 | [MiniKimi-K3](models/minikimik3.md) · [MiniQwen4](models/miniqwen4.md) |
| 压缩注意力与稀疏检索 | [MiniDeepSeek-V4](models/minideepseekv4.md) · [MiniDeepSeek-V4.1](models/minideepseekv41.md) |

## 实验报告

- [循环深度对语言建模的影响](experiments/miniinkling2-training.md)比较同一参数规模的单圈与三圈模型，用验证损失、英语文本预测和语法最小句对衡量差异。
- [普通话语法评测](experiments/miniinkling2-chinese.md)给出 SLING 九类语言现象的分项结果，以及按句对和按现象汇总的区别。
- [图文生成中的监督信号](guides/learning-path.md)从一条样本的训练标签出发，再用配对留出图像检查回答是否随图像改变。

[代码结构](architecture.md) · [架构图与素材](assets/README.md) · [训练方案原文](training-strategies/README.md)
