# MiniDeepSeek-V4

MiniDeepSeek-V4 用 12 层文本模型实现 DeepSeek-V4 的两种历史压缩方法。每层都保留最近 128 个 token 的原始键值，较早的位置以不同粒度压缩，以便模型在同一段文本中兼顾近期细节和远处线索。研究配置宽度为 512，共 243,983,472 个浮点参数，计入全部专家与文本 MTP 模块。前两层用于路由的固定整数表另计。[研究配置](../../configs/strategies/minideepseekv4-v2.json) · [固定上游源码](../../third_party/upstream/deepseek-v4-60d8d70)

## 官方报告结构图

![DeepSeek-V4 架构图，包含局部与压缩注意力、mHC 残差连接及 MoE。](../assets/upstream/deepseek-v4-architecture.png)

图中的窗口注意力与压缩注意力共同处理历史。缩小模型时，局部窗口、压缩比和可选择的块数分别配置。图取自 DeepSeek-AI 技术报告 Figure 2。[报告原图](https://arxiv.org/pdf/2606.19348v1#page=6) · [图像出处](../assets/upstream/README.md)

## 长序列的三个读取尺度

| 层号 | 局部窗口之外还可以读取什么？ |
|---|---|
| 1、2 | 只使用滑动窗口注意力（SWA）。 |
| 3、5、7、9、11 | CSA 将每 4 个 token 池化成一个历史表示。稠密阶段读取全部已完成的可见块，稀疏阶段由索引器选择至多 8 个块。 |
| 4、6、8、10、12 | HCA 每 128 个 token 生成一个压缩表示，注意力读取全部已完成且因果可见的块。 |

CSA 和 HCA 都直接读取压缩后的 KV，与局部原始 KV 一起归一化。以一个 64-token 序列为例，CSA 层已有完整的 4-token 块，HCA 层的第一个 128-token 块尚未完成。要观察 HCA 读取远处内容，应给模型更长的序列。[注意力实现](../../minifrontier/models/minideepseekv4/attention.py)

<details>
<summary>展开本地 Decoder 的计算图</summary>

```mermaid
flowchart TD
    T[文字 token] --> E[词嵌入]
    V[可选视觉阶段：图片 / 视频帧] -.-> VT[Vision-Exp 编码与投影]
    VT -. 替换媒体位置；不计入文本参数量 .-> E
    E --> R[扩展为四路残差]
    R --> D[12 层 Decoder]
    subgraph B[每层的计算顺序]
        P[mHC 读出 + RMSNorm] --> A[SWA 局部注意力 + 本层压缩路径]
        A --> U[mHC 残差混合与注入]
        U --> P2[mHC 读出 + RMSNorm]
        P2 --> M[MoE：32 专家选 2 + 1 共享专家]
        M --> U2[mHC 残差混合与注入]
    end
    D -. 局部展开 .-> P
    D --> F[最终四路状态]
    F --> H[mHC 输出汇合 + 词表头 → 下一 token]
    F -.-> MT[文本 MTP 辅助分支]
    N[下一 token 嵌入] -.-> MT
    MT -. 复用词表头 .-> O[再下一 token]
```

</details>

## 四路残差与专家选择

每个 token 维护四份 512 维残差状态。mHC 用输入系数汇合四路向量，为注意力或前馈层提供输入。写回时，一个 4 × 4 的非负矩阵混合原状态，再按四个输出系数加上新计算的结果。矩阵经过 20 次 Sinkhorn 归一化，使行和、列和接近 1。[mHC 与来源组件](../../minifrontier/models/minideepseekv4/upstream_layers.py)

前两层用 token ID 查询固定哈希表。在同一层，同一个 ID 总是选中相同的专家。后十层依据当前隐藏状态选择专家，同一个词也可以随上下文改变去向。每层从 32 个路由专家中选 2 个，另有一个始终参与计算的共享专家。[路由实现](../../minifrontier/models/minideepseekv4/expert.py)

文本训练另设一个 MTP 模块。主干在位置 `t` 预测 `t+1`，MTP 结合主干状态和真实的下一 token 预测 `t+2`，辅助损失系数为 0.3。Vision-Exp 路径使用自己的配置，在文本主干上另接视觉编码器。[MTP](../../minifrontier/models/minideepseekv4/mtp.py) · [视觉扩展配置](../../configs/strategies/minideepseekv4-vision-v1.json)

## 运行与训练

安装依赖后，可用微型文本配置跑通 CPU 上的数据准备、训练与生成。[安装指南](../guides/installation.md) · [各阶段输出](../guides/quickstart.md)

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MINIFRONTIER_MIN_FREE_GIB=1 \
  uv run minifrontier quickstart --model minideepseekv4 --device cpu \
  --output outputs/deepseek-quickstart
```

研究配置使用 65,536 词表和 4,096 的上下文上限。D1、D2 训练基础表示，D3 蒸馏索引器，D4、D5 使用稀疏注意力继续训练。[训练与恢复](../guides/training.md) · [阶段配方](../pretraining-plan.md) · [V4.1 的跨层历史读取](minideepseekv41.md)
