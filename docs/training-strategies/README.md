# 训练方案原文

本目录保存模型设计、阶段预算及初始化方案的原始版本。需要运行命令或当前模型的结构说明时，使用表中相应的入口。

| 原始方案 | 主要内容 | 当前入口 |
|---|---|---|
| [01 · Kimi，2026-09-08](2026-09-08/01-MiniKimi-K3-全流程训练与结构改造方案.md) | 联合预训练、视觉、MTP 与后训练路线 | [模型说明](../models/minikimik3.md) |
| [02 · Qwen，2026-09-08](2026-09-08/02-MiniQwen4-全流程训练与结构改造方案.md) | dense/indexer/sparse 阶段及多模态改造 | [模型说明](../models/miniqwen4.md) |
| [03 · DeepSeek-V4，2026-09-08](2026-09-08/03-MiniDeepSeek-V4-全流程训练与结构改造方案.md) | 文本优先训练、视觉迁移与草稿路线 | [模型说明](../models/minideepseekv4.md) |
| [04 · MF1.0，2026-09-09](2026-09-09/04-MiniFrontier1.0-原生多模态融合架构与全流程实现方案.md) | 原生多模态融合结构与全流程设计 | [结构图与状态](../models/minifrontier1.md) |
| [05 · 四模型执行方案，2026-09-10](2026-09-10/05-four-model-pretraining-execution-plan.md) | 当时的数据、资源、测速和阶段安排 | [预训练主计划](../pretraining-plan.md) |
| [06 · 初始化复核，2026-09-10](2026-09-10/06-recipe-initialization-review.md) | 配方初始化、恢复与阶段继承检查 | [历史配方与继承规则](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/archive/experiments/2026-09-10-pretraining-cutover/working-recipes.md) |
| [07 · V4.1 / MF1.1，2026-09-14](2026-09-14/07-v41-mf11-implementation-and-training.md) | 新版结构、融合取舍、独立训练与数据复用 | [V4.1](../models/minideepseekv41.md)、[MF1.1](../models/minifrontier11.md) |

## 原文与复现

Kimi、Qwen 和 DeepSeek-V4 的计划通过 `source_document_sha256` 标识对应原文。MF1.0 的来源映射也引用固定的设计稿。要重建一项历史实验，可用训练时的 Git 提交读取设计稿和参数，再与检查点记录的来源核对。[策略配置目录](../../configs/strategies) · [MF1 来源映射](../../configs/minifrontier1/source-map.json)

[阶段与预算说明](../pretraining-plan.md) · [当前模型参考](../README.md#模型参考)
