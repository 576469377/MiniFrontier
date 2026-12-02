# 文档导航

首次阅读可从[一条样本到一次回答](guides/learning-path.md)入手，在 CPU 上跑通 MF1.0，随后比较训练前缀、助手标签和模型的实际生成。

[项目首页](../README.md) · [模型结构与配图](#模型结构与阅读顺序) · [实验结果](experiments.md) · [历史档案](archive/README.md)

## 开始实践

| 需要做什么 | 入口 |
|---|---|
| 在 CPU 或单卡上训练循环模型，比较一圈与三圈 | [MiniInkling-2 训练指南](models/miniinkling2.md) · [实验结果](experiments.md) |
| 使用 MF1.0 / MF1.1 的数据、训练、恢复和生成入口 | [MF1 操作指南](guides/minifrontier1.md) |
| 了解 V4.1 / MF1.1 的结构、配置和版本关系 | [V4.1 模型页](models/minideepseekv41.md)、[MF1.1 模型页](models/minifrontier11.md)、[联合方案](training-strategies/2026-09-14/07-v41-mf11-implementation-and-training.md) |
| 了解实际使用的数据、处理方法和数据许可 | [数据来源说明](guides/data-sources.md) |
| 运行 Kimi、Qwen、DeepSeek-V4 的离线 CPU / 3090 示例 | [来源模型最小示例](guides/quickstart.md) |
| 查看来源模型训练及按版本说明的后训练、草稿流程 | [训练](guides/training.md)、[后训练](guides/posttraining-adaptation.md)、[草稿](guides/draft-adaptation.md) |
| 在浏览器中比较各版本的实验检查点 | [实验 Demo](guides/demo-experiments.md) |
| 查阅旧课程的阶段、运行和检查点 | [六模型阶段计划](pretraining-plan.md) · [历史实验与核查](archive/README.md) |
| 参与代码开发或了解分发范围 | [架构与目录](architecture.md)、[贡献指南](../CONTRIBUTING.md)、[研究预览范围](releases/v0.1.0.md) |

## 模型结构与阅读顺序

| 模型展示页 | 阅读重点 | 操作入口 |
|---|---|---|
| [MiniInkling-2](models/miniinkling2.md) | 跨圈消息、分圈缓存和滚动训练 | [交互手册](../minifrontier/inference/web/handbook.html) |
| [MiniFrontier1.1](models/minifrontier11.md) | MF1 注意力与视觉输入、Single-Pass mHC、Muon / Sinkhorn、关闭 MTP | [MF1 指南](guides/minifrontier1.md) |
| [MiniDeepSeek-V4.1](models/minideepseekv41.md) | CED / CSA2、Single-Pass mHC、Engram 与直接稀疏训练 | [模型页操作入口](models/minideepseekv41.md) |
| [MiniFrontier1.0](models/minifrontier1.md) | 原生视觉输入、16 层融合顺序、四路 GR 与 MTP 数据流 | [MF1 指南](guides/minifrontier1.md) |
| [MiniQwen4](models/miniqwen4.md) | GDN / QSA、四路 GR 与浅层 PLE | [来源模型示例](guides/quickstart.md) |
| [MiniKimi-K3](models/minikimik3.md) | KDA / MLA、AttnRes 与 LatentMoE | [来源模型示例](guides/quickstart.md) |
| [MiniDeepSeek-V4](models/minideepseekv4.md) | SWA / CSA / HCA、mHC 与 hash routing | [来源模型示例](guides/quickstart.md) |

模型页说明数据流、模块计算、配置、来源差异和验证范围。图中层号从 1 开始，参数量对应研究配置；微型示例使用更小的容量。MF1.0 与 MF1.1 使用独立模型包，保留共用的 `mf1` 命令并按版本分派；V4 与 V4.1 也分别实现和训练。旧检查点不能直接用作新结构的恢复点。

## 实验文档中的常用术语

| 术语 | 含义 |
|---|---|
| CE token | 实际参与主语言预测损失的 token 位置；不等于全部输入位置，也不包含单独计数的 MTP 目标 |
| microbatch / 梯度累积 | 一次前后向处理的样本数，以及完成一次优化器更新前累积的微批次数 |
| pilot / acceptance | 小预算诊断或配方试验，独立于正式主训练记账；完成诊断不代表模型具备可用能力 |
| checkpoint / 精确恢复 | 包含权重及训练状态的检查点；恢复时还要核对代码、数据、词表和配置 |
| 版本与校验值 | Git 提交定位源码，文件哈希核对内容；精确标识保存在复现记录中 |
| 历史快照 | 截至所标日期的记录；“运行中”描述采集时的状态，不是实时监控 |

## 目录约定

| 目录 | 保存内容 |
|---|---|
| [guides/](guides/README.md) | 安装、数据、训练、评估和推理步骤 |
| [models/](models) | 七个版本的结构图、模块计算、来源与能力状态 |
| [experiments/](experiments.md) | 当前实验的方法、结果、曲线及复现材料 |
| [assets/](assets/README.md) | 原创项目封面、各模型结构图和有出处的报告配图 |
| [operations/](operations/experiment-management.md) | 在本地登记、训练、恢复、监控与处理产物 |
| [training-strategies/](training-strategies/README.md) | 固定版本的训练方案，训练器核对其内容校验值 |
| [releases/](releases/v0.1.0.md) | 软件分发范围与发布准备 |
| [archive/](archive/README.md) | 旧运行快照、性能审计、调度清理记录及早期设计 |

文档修改与开发检查见[贡献指南](../CONTRIBUTING.md)；图示文件及来源见[素材索引](assets/README.md)。
