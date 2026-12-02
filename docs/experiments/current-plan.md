# 当前实验取舍

截至 2026-12-03，个人训练路线集中在 MiniInkling-2。第一步是在 CPU 上训练一份可生成文本的检查点，第二步是用单张消费级显卡复现实验，第三步是在未参与训练的中英文句子上核对变化。[个人训练指南](../models/miniinkling2.md) · [运行与评测记录](miniinkling2-training.md)

| 项目 | 本轮安排 | 它能回答什么 |
|---|---|---|
| 159 万参数，单圈与三圈教学版 | 两组均已训练 2,048 步，完成完整 WikiText-2、完整 BLiMP 与中文 SLING 子集 | 在相同参数量和训练样本数下，多两圈计算怎样影响文本预测与语法偏好？ |
| 2,489 万参数，4,096 词表 | 保留单卡终点，做外部基准与中文分项分析 | 一张消费级显卡能否恢复这份权重？训练改善了哪类语言现象？ |
| 3,303 万参数，20,000 词表 | 从原三卡第 128 步接到单卡第 256 步，累计训练 3,133,440 个预测位置 | 全局批量固定为 48 条时，个人显卡怎样分批反传并保留原训练进度？ |
| 四色识别、人工换图、短答补训 | 留作既有教程与故障复盘，本轮停止追加预算 | 四色实验用两颗种子都得到了 96/96 随图换色、灰图 24/96。短答补训后独立面板 3/48 答对、47/48 能自行终止，可以区分这两种能力。[历史结果](../guides/learning-path.md) |
| 其他六个模型的原阶段 | 保留分词器、阶段与恢复点，暂停调度 | 要研究视觉或长上下文时，可以直接回到对应的源代码和已有课程。[恢复点清单](miniinkling2-training.md#原有六个基座) |

固定文本和种子后，平均验证损失用于检查训练是否学习。WikiText-2 的 bits/byte 衡量独立英语文章上的预测成本，BLiMP 与 [SLING 普通话最小句对](miniinkling2-chinese.md)用来检查具体语法现象。比较不同词表时使用 bits/byte；比较单圈与三圈时同时给出每个 token 的层调用次数，读者可以看到额外的计算代价。

原有六个基座的阶段预算、数据与转换要求保存在[基础预训练计划](../pretraining-plan.md)，运行模板见 [configs/experiments.json](../../configs/experiments.json)。历史证据包括[执行审计](../archive/audits/training-infrastructure.md)、[固定权重诊断](../archive/experiments/checkpoint-diagnostics-2026-09-14/README.md)和[数据准备快照](../archive/experiments/2026-09-10-pretraining-cutover/next-phase-preparation-2026-09-12.json)。
