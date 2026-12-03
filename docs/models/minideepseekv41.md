# MiniDeepSeek-V4.1

MiniDeepSeek-V4.1 把 12 层因果主干分成前后两组。前六层编码已经出现的 token，后六层可以反复读取这份编码结果，同时在各自的局部窗口内计算注意力。默认文本配置含 242,393,544 个浮点参数、65,536 词表和 4,096 个上下文位置。[文本配置](../../configs/minideepseekv41.json) · [固定上游源码](../../third_party/upstream/deepseek-v4.1-dba1be0)

![MiniDeepSeek-V4.1 的六层因果编码器、六层解码器与跨层复用的全局 KV 和索引。](../assets/minideepseekv41-architecture.svg)

先沿图中的全局 KV 连接走一遍。第 7 层从前六层的最终表示构造全局键值，第 9、11 层可以换一组历史位置，仍然使用第 7 层的键值。这种跨层复用来自 CED 和 CSA2 的组合，两组层都只能看到当前位置及其以前的输入。[放大原图](../assets/minideepseekv41-architecture.svg) · [模型主干](../../minifrontier/models/minideepseekv41/modeling.py)

## 层间共享的内容

| 层号 | 如何取得全局历史 |
|---|---|
| 1、2 | 只读取本层的 128-token 滑动窗口。 |
| 3、5 | 各自将每两个历史 token 池化为一个 KV，建立索引键并挑选可见块（Full）。 |
| 4、6 | 分别沿用第 3、5 层的 KV 与选中块（Reuse）。 |
| 7 | 从最终编码状态逐位置构建全局 KV、索引键和选择结果（Full）。 |
| 9、11 | 用新的查询重新打分和选位置，保留第 7 层的 KV 和索引键（Reindex）。 |
| 8、10、12 | 保留第 7 层的 KV，使用最近一次挑出的全局位置（Reuse）。 |

表中的共享只涉及全局历史，每层仍以自己的隐藏状态处理局部窗口。索引器有 4 个宽度为 32 的头，最多取 16 个全局位置。默认文本配置直接选择候选位置。图文联合配置启用分层索引，先从最多 16 个块中得到候选，每块 8 个位置。生成时，本地参考缓存会重算完整前缀。[CSA2 实现](../../minifrontier/models/minideepseekv41/attention.py) · [图文联合配置](../../configs/strategies/minideepseekv41-vision-main.json) · [生成缓存](../../minifrontier/models/minideepseekv41/cache.py)

## 残差、专家与词组记忆

Single-Pass mHC 在四路残差之间传递读写系数。一次子层调用读入前一子层留下的系数，本次算出的输入系数则交给下一子层。当前输出通过四个写门和一个经 Sinkhorn 归一化的 4 × 4 矩阵并入残差。每层前馈网络按内容从 32 个路由专家中选 2 个，另加一个共享专家。[残差实现](../../minifrontier/models/minideepseekv41/residual.py) · [专家实现](../../minifrontier/models/minideepseekv41/expert.py)

第 2、5 层还引入 Engram。连续的 token ID 构成 n-gram，经多个哈希头取得可训练的词组向量，再由当前隐藏状态控制注入量。这条路径可以为反复出现的短词组保存局部特征。[Engram 实现](../../minifrontier/models/minideepseekv41/engram.py)

## 训练安排

文本主干直接使用稀疏注意力。语言目标在有效位置预测下一 token，索引器另用已选历史的注意力概率作监督。矩阵参数、嵌入表和标量参数分别使用 Muon、Sinkhorn 和 AdamW 分组更新。[训练计划](../../configs/strategies/minideepseekv41-plan.json) · [优化器实现](../../minifrontier/training/v41_optim.py)

图文训练分三步。先用成对的图像和标题训练视觉塔，再借一个临时解码器学习图像描述，最后取出视觉塔接入正式语言主干，联合训练文本和图像样本。文本配置只含语言主干，可用 `minifrontier generate --image` 加载带视觉塔的检查点。实际模型是否用到了图像，可保持问题不变，换图比较回答。[视觉课程与命令](../guides/v41-vision-curriculum.md) · [换图实验](../guides/learning-path.md#看图时模型用了什么)
