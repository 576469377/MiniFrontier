# 六个模型怎样开始视觉训练

从零训练一座视觉塔，再把它接到语言模型，是两个可以独立选择的步骤。MiniKimi-K3 从第一步就一起训练视觉塔和最终主干。MiniDeepSeek-V4.1 先让视觉塔学会匹配图像与描述，再用临时解码器训练图像描述，最后迁移到正式主干。这两种课程需要保存的权重和测量的指标各不相同。

| 模型 | 仓库中的训练顺序 | 来源和设计边界 |
|---|---|---|
| MiniKimi-K3 | K1 随机初始化塔、投影和主干，计划曝光 20 万次图像。K2 加入视频。 | Kimi K3 比较过 SigLIP 初始化，最终选择从零联合训练 MoonViT-V2。[报告 §2.4、§3.3](https://arxiv.org/pdf/2607.24653) |
| MiniQwen4 | Q1 从零联合训练，计划曝光 30 万次图像。Q2 加入视频。 | 来源配置 `qwen4_exp` 对应 Qwen3.8-Flash-Next，包含 27 层 ViT。本地视觉初始化和冻结安排由项目选定。[技术报告](https://arxiv.org/abs/2608.30320) · [官方配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) |
| MiniDeepSeek-V4 | D1–D5 是文本课程。视觉扩展从已有文本权重接塔，先训练视觉模块，再做图文联合训练。 | 文本模型与后续发布的 Flash-Vision-Exp 对应不同配置。公开视觉实现给出塔与投影的结构。[V4 报告](https://arxiv.org/pdf/2606.19348v1) · [Vision-Exp 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/blob/6821d6ad3681a4b137b066b76094fa82ebd0a380/README.md) |
| MiniDeepSeek-V4.1 | V-C 学图文对比，V-AR 用临时解码器学图像描述，联合阶段接入新的语言主干。早期同时随机初始化塔和主干的实验另有记录。 | 原报告先做 SigLIP 和自回归视觉预训练，再在主干训练中分段解冻视觉塔。[报告 §4.2.2](https://arxiv.org/pdf/2609.19969) · [复现命令与预算](v41-vision-curriculum.md) |
| MF1.0 | P0 随机初始化视觉塔、融合接口和主干，P1 继承本模型的 P0 权重。 | 本项目设计。[MF1.0 架构](../models/minifrontier1.md) |
| MF1.1 | 复用 MF1.0 的视觉处理方式，独立初始化 P0，新的残差主干和优化器接续本版本的训练。 | 本项目设计。[MF1.1 架构](../models/minifrontier11.md) |

## 如何比较两种课程

视觉塔单独训练时，可以在留出的图文对上做双向检索。取一张图，在候选描述中寻找其原始描述，再反过来用描述找图。接入语言主干后，需要另外测量模型能否根据图像回答问题。固定一道题，分别输入正确图片和另一张图，记录短答正确率。读文档和图表时还可以逐行计算 OCR 字符错误率。[V4.1 的换图实验](learning-path.md#看图时模型用了什么)

要单独观察融合接口的作用，可从已有语言底座和固定的视觉塔开始，只训练连接二者的投影。[MiniMind-V 的冻结视觉塔方案](https://github.com/jingyaogong/minimind-v)
