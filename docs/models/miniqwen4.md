# MiniQwen4

MiniQwen4 是 Qwen3.8-Flash-Next 的缩比实现，沿用上游源码目录 `qwen4_exp` 的命名。模型以递推状态处理大多数层，每四层安排一次对历史 token 的直接读取。研究配置有 16 层、宽度 512，共 513,405,536 个浮点参数，计入视觉塔、全部专家和多 token 预测模块。[研究配置](../../configs/strategies/miniqwen4-v2.json) · [固定上游源码](../../third_party/upstream/qwen4_exp-4177486)

## 官方报告结构图

![Qwen3.8-Flash-Next 的 Decoder，显示 GDN、QSA、GR、PLE 和 MTP 的相对位置。](../assets/upstream/qwen3.8-next-architecture.png)

图中主干每经过三层 Gated DeltaNet（GDN），便进入一层 Qwen Sparse Attention（QSA）。沿这两类层的输入向上看，可以找到贯穿网络的四路残差。图取自 Qwen Team 的技术报告 Figure 1。[报告原图](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/69885871a64393807d988b27b1b5e380e8f28526/tech_report.pdf#page=2) · [图像出处](../assets/upstream/README.md)

## 一次前向如何读取历史

第 1 至 3 层用 GDN 将当前 token 写入递推状态。Q、K、V 先经过核宽 4 的因果卷积，随后按门值更新记忆矩阵。这个单元有 4 个 key 头和 12 个 value 头，每个头宽 64。第 4 层改由 8 个查询头读取 2 组 KV。相同的层序在第 8、12、16 层再次出现。[GDN](../../minifrontier/models/miniqwen4/gdn.py) · [QSA](../../minifrontier/models/miniqwen4/qsa.py)

QSA 的训练分三个阶段。稠密阶段读取所有可见的历史位置。蒸馏阶段固定主干，让索引器学习稠密注意力在每个 4-token 块上分配的概率。稀疏阶段先挑块，再从选中块中读取原始 token 的 KV。配置中的预算 512 对应最多 128 个完整块，末尾未满一块的可见位置另外保留。[阶段切换与模型实现](../../minifrontier/models/miniqwen4/modeling.py)

<details>
<summary>展开本地 Decoder 的计算图</summary>

```mermaid
flowchart TD
    T[文字 token] --> E[词嵌入]
    V[图片 / 视频帧] --> VT[原生 ViT + 空间合并与投影]
    E --> I[在媒体位置插入视觉特征]
    VT --> I
    I --> R[扩展为四路残差]
    R --> D[16 层 Decoder]
    P[PLE：局部 n-gram 特征] -. 第 2 层入口 .-> D
    subgraph B[每层的计算顺序]
        A[GR 读取] --> AT[按层选择 GDN 或注意力 / QSA]
        AT --> AI[GR 注入四路残差]
        AI --> M[GR 读取 → 64 专家选 4 + 共享专家]
        M --> MI[GR 注入四路残差]
    end
    D -. 局部展开 .-> A
    D --> F[最终四路状态]
    F --> H[GR 读出 + 词表头]
    H --> O[下一 token]
    F -.-> MT[四流 MTP 辅助分支]
    N[下一 token 嵌入] -.-> MT
    MT -. 独立 MTP 词表头 .-> O2[再下一 token]
```

</details>

## 残差、查表与专家

| 位置 | 作用 |
|---|---|
| 每个注意力与前馈子层 | Gated Residual（GR）从四路状态逐通道门控读取，用四个写门把子层输出加回各路。 |
| 第 2 层 | PLE 以二元组和三元组查表，每种长度用两个哈希头。拼接后的 512 维特征经门控和因果卷积注入残差。 |
| 每个前馈层 | 给每个 token 从 64 个专家中选 4 个，另有一个共享专家。两类专家的中间宽度均为 192。 |
| 视觉入口与辅助预测 | 12 层视觉编码器将像素投影至语言宽度，一个四流 MTP 模块用真实的下一 token 辅助预测再下一 token。MTP 使用独立输出头。 |

[PLE 实现](../../minifrontier/models/miniqwen4/upstream_ple.py) · [视觉编码器](../../minifrontier/models/miniqwen4/vision.py) · [MTP 实现](../../minifrontier/models/miniqwen4/mtp.py)

## 运行与训练

在仓库根目录安装依赖后，可以用微型文本配置验证从数据准备到生成的流程。产物写入 `outputs/qwen-quickstart/`。[安装指南](../guides/installation.md) · [各阶段输出](../guides/quickstart.md)

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MINIFRONTIER_MIN_FREE_GIB=1 \
  uv run minifrontier quickstart --model miniqwen4 --device cpu \
  --output outputs/qwen-quickstart
```

研究配置使用 65,536 词表，最大上下文为 4,096。正式训练由稠密主干进入索引器蒸馏，再切换到稀疏续训。[训练与恢复](../guides/training.md) · [阶段配方](../pretraining-plan.md) · [组件许可](../../THIRD_PARTY_NOTICES.md)
