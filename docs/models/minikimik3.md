# MiniKimi-K3

MiniKimi-K3 是 Kimi K3 的缩比多模态模型。注意力沿序列读取此前的 token，AttnRes 则读取同一位置在先前网络层留下的表示。研究配置有 12 层、宽度 512，共 204,526,216 个浮点参数，包含视觉编码器、全部专家和一个辅助预测模块。[研究配置](../../configs/strategies/minikimik3-v2.json) · [固定上游源码](../../third_party/upstream/kimi-k3-c5d1dd4)

## 官方报告结构图

![Kimi K3 的跨层残差块、两类注意力、专家层与 MoonViT-V2 视觉入口。](../assets/upstream/kimi-k3-architecture.png)

图的右下角显示视觉特征与词向量进入同一个 Decoder，三层 KDA 后接一层 gated MLA。指向各残差块的连线展示了 AttnRes 可以从哪些深度读取信息。图取自 Moonshot AI / Kimi Team 的技术报告 Figure 2。[报告原图](https://github.com/MoonshotAI/Kimi-K3/blob/3cb39dfd32e51c3328e2e4b4af21341247d06c43/k3_tech_report.pdf#page=3) · [图像出处](../assets/upstream/README.md)

## 沿序列读取，沿深度汇合

Kimi Delta Attention（KDA）在每个头上维护一个 64 × 64 的递推状态，用当前 token 的门控更新写入新内容。第 4、8、12 层改用 gated MLA，从过去各位置的低维键值表示形成因果注意力，输出再经过门控。本地配置中，查询的低秩宽度为 128，KV 潜在宽度为 64。所选上游实现使用 NoPE，该 MLA 路径不施加旋转位置编码。[注意力实现](../../minifrontier/models/minikimik3/upstream_layers.py)

AttnRes 每四层形成一个残差块。注意力和前馈子层各有自己的可学习查询，给已经完成的块和当前残差前缀打分，再用 softmax 权重汇合。这样，第 12 层可以按内容选择较浅的表示。同一 token 的深度读取与不同 token 之间的序列读取分别计算。[AttnRes](../../minifrontier/models/minikimik3/attnres.py) · [层调度](../../minifrontier/models/minikimik3/modeling.py)

<details>
<summary>展开本地 Decoder 的计算图</summary>

```mermaid
flowchart TD
    T[文字 token] --> E[词嵌入]
    V[图片 / 视频帧] --> VT[MoonViT-V2 + 特征合并与投影]
    E --> I[在媒体位置插入视觉特征]
    VT --> I
    I --> D[12 层 Decoder]
    subgraph B[每层的计算顺序]
        R[AttnRes 汇合历史块与当前前缀] --> N1[RMSNorm]
        N1 --> A[按层选择 KDA 或 gated MLA]
        A --> U[更新当前残差前缀]
        U --> R2[AttnRes 汇合 + RMSNorm]
        R2 --> M[第 1 层：普通 FFN；第 2–12 层：LatentMoE]
        M --> U2[更新当前残差前缀]
    end
    D -. 局部展开 .-> R
    D --> F[最终 AttnRes 汇合 + RMSNorm]
    F --> H[词表头 → 下一 token]
    F -.-> MT[MTP 辅助分支]
    BR[残差块历史] -.-> MT
    N[下一 token 嵌入] -.-> MT
    MT -. 复用词表头 .-> O[再下一 token]
```

</details>

## 专家与多模态输入

第 1 层使用中间宽度 2,048 的普通前馈网络。从第 2 层起，路由器读取完整的 512 维表示，在 32 个专家中选 2 个。选中的专家在 256 维潜在空间处理 token，加权汇合后再投回 512 维。共享分支直接读取全宽表示，两个共享专家合计具有 512 的中间宽度。两条分支的输出相加。[专家与路由](../../minifrontier/models/minikimik3/routing.py)

图像或视频帧先通过 12 层、宽度 384 的 MoonViT-V2。视觉特征经空间合并和投影后替换序列中的媒体占位。训练配置还加入本项目的 MTP 辅助分支，用主干状态、历史残差块和真实的下一 token 预测再下一 token。[视觉实现](../../minifrontier/models/minikimik3/vision.py) · [MTP 实现](../../minifrontier/models/minikimik3/mtp.py)

## 运行与训练

在仓库根目录安装依赖后，可以用微型文本配置验证从数据准备到生成的流程。产物写入 `outputs/kimi-quickstart/`。[安装指南](../guides/installation.md) · [各阶段输出](../guides/quickstart.md)

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MINIFRONTIER_MIN_FREE_GIB=1 \
  uv run minifrontier quickstart --model minikimik3 --device cpu \
  --output outputs/kimi-quickstart
```

研究配置使用 65,536 词表，最大上下文为 4,096。K1 至 K4 的课程逐步调整序列长度、图像曝光量与数据质量。[训练与恢复](../guides/training.md) · [阶段配方](../pretraining-plan.md) · [Kimi K3 组件许可](../../LICENSES/LicenseRef-Kimi-K3.txt)
