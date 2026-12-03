# 实验结果

MiniInkling-2 的循环实验让同一组中间层处理一段文本一次或三次。MiniDeepSeek-V4.1 的换图实验则固定模型与问题，观察回答是否随图片改变。下面按实验列出数据、结果和单卡训练成本。

## 循环深度

两份 159 万参数的 MiniInkling-2 使用相同的初始权重，按相同顺序读入 16,384 条序列。单圈模型每个 token 经过 4 次层计算，三圈模型经过 8 次。训练结束时，三圈模型在 WikiText-2 上的预测成本略低，在 BLiMP 的 67,000 对英语句子中少选对了 535 对。[配对实验与评测协议](experiments/miniinkling2-training.md#同样的数据训练一圈还是三圈)

[![十个共同测点逐行列出单圈与三圈的验证损失，右侧圆点和末步菱形标出差值。](experiments/miniinkling2/loop-loss-difference.svg)](experiments/miniinkling2/loop-loss-difference.svg)

每行比较两组在同一步、同一批留出文本上的损失。右栏以 0.001 nats/token 为单位，第 2,048 步的 +13.88 对应三圈的 NLL 低 0.01388 nats/token。这一组运行使用同一个随机种子，两种循环深度的层计算次数不同。[原始差值图](experiments/miniinkling2/loop-loss-difference.png)

## 独立评测

| 问题 | 对照设计 | 观察结果 |
|---|---|---|
| 中文语法偏好是否改善？ | 三种配置分别对比随机初始化与预训练权重，在相同的 2,432 对普通话句子上评分。 | 159 万参数模型按九类现象等权平均从 50.35% 升至 57.87%，逐题正确数从 1,418 降至 1,233。[分项结果与两种平均](experiments/miniinkling2-chinese.md) |
| 多模态模型能否根据图片改变回答？ | 固定 V4.1 的权重与问题，仅对调答案不同的配对图片。 | 一份图文微调权重在原图上答对 46/180，换图后按原答案计分为 37/180。[样本、评分与误差区间](guides/learning-path.md#看图时模型用了什么) |

## 单卡训练

3,303 万参数版 MiniInkling-2 以每批 16 条、累积 3 次梯度的方式，在一张 24 GiB RTX 3090 上接续三卡检查点。每次更新仍有 48 条序列参与。固定验证集上的平均负对数似然从第 128 步的 6.8876 降至第 256 步的 6.3792，峰值张量显存为 8.95 GiB。[实验设计与实测显存](experiments/miniinkling2-training.md#3303-万参数版在一张-3090-上续训) · [个人训练指南](guides/miniinkling2.md)

早期模型诊断与运行快照可在[固定版本的历史实验目录](https://github.com/576469377/MiniFrontier/tree/817afd7838dc163f8453bc822557fb661d07db17/docs/archive)查阅。
