# MiniFrontier1.0

MiniFrontier1.0（MF1.0）是项目自研的图文模型。文字、图像和采样视频帧先变成同一宽度的序列，再经过 16 层因果 Decoder。主干交替使用递推记忆、压缩历史与原始 token 检索。研究配置共 228,235,809 个参数，包含视觉编码器、全部专家和一个多 token 预测模块。[228M 配置](../../configs/minifrontier1/model_228m_native.json) · [模型实现](../../minifrontier/models/minifrontier1/modeling.py) · [各组件来源](../../configs/minifrontier1/source-map.json)

## 从像素到词表

![MF1.0 全图。文本词嵌入与视觉特征汇入 16 层主干，底部区分语言输出与 MTP 辅助预测。](../assets/minifrontier1-detail.svg)

图中两条输入路径在首层前汇合。以一张处理后恰为 224 × 224 的图片为例，视觉塔先取出 14 × 14 个空间 patch，再按 2 × 2 合并，得到 49 个视觉特征。投影将每个特征变成 512 维向量，逐个替换序列中的媒体占位。文字和图像随后经过相同的 Decoder。输出时，四路状态汇合为一个向量，再由独立词表头产生 32,768 个分数。[放大原图](../assets/minifrontier1-detail.svg) · [视觉塔](../../minifrontier/models/minifrontier1/vision.py) · [媒体处理](../../minifrontier/models/minifrontier1/processing.py)

## 三种注意力如何读取历史

![KDA 保存递推矩阵，CSA 读取局部与压缩键值，QSA-MLA 按块检索后读取选中位置的键值。](../assets/minifrontier1-attention.svg)

| 层号，从 1 开始 | 模块 | 当前 token 可以取得什么？ |
|---|---|---|
| 1–3、5–7、9–11、13–15 | KDA | 当前查询读取已用门控 delta 规则更新的记忆。每头一份 64 × 64 状态，序列变长时矩阵大小固定。 |
| 4、12 | CSA | 读取最近 128 个原始位置，以及按 4 个 token 合成的压缩 KV。进入稀疏训练后，索引器至多选 64 个压缩块。 |
| 8、16 | QSA-MLA | 先选历史块，再读取块内原始位置各自的潜在 KV。稀疏阶段还保留局部窗口和已可见的媒体位置。 |

例如索引器命中同一段四个词，CSA 使用这四个词合成的表示，QSA-MLA 则能分别给四个位置分配权重。压缩与检索都遵守样本及因果边界。QSA-MLA 保留随上下文增长的逐 token 历史。[放大原图](../assets/minifrontier1-attention.svg) · [KDA](../../minifrontier/models/minifrontier1/kda.py) · [CSA](../../minifrontier/models/minifrontier1/csa.py) · [QSA-MLA](../../minifrontier/models/minifrontier1/qsa_mla.py)

## 四路残差与专家

![单层 Decoder 的两次门控残差读写，以及并行的路由专家与共享专家分支。](../assets/minifrontier1-decoder.svg)

一个 token 进入主干时，它的 512 维表示复制成四路状态。注意力前的 GR（Gated Residual）对四路归一化，再用逐通道读门取出一个 512 维输入。注意力输出按四个标量写门更新各路。接下来的专家层有自己的一套读门和写门。于是四路状态可以经历不同的更新，而每个子层仍然只处理 512 维输入。[放大原图](../assets/minifrontier1-decoder.svg) · [GR 实现](../../minifrontier/models/minifrontier1/residual.py)

路由器读取这一完整输入，在 32 个专家中选 4 个。路由分支将特征降到 256 维，执行选中的专家，加权求和后再投回 512 维。共享专家在每个有效 token 上都执行，其前馈中间宽度为 768。两条分支相加后写回残差。[专家层](../../minifrontier/models/minifrontier1/moe.py)

第 2 层还有一个浅层 lookup。当前文本 token 与之前的 token 构成二元组和三元组，各用两个哈希头查表。查表结果经过投影、门控和因果卷积注入残差。媒体、控制 token 和样本边界会重置这里的文本历史。[Lookup 实现](../../minifrontier/models/minifrontier1/lookup.py)

## 辅助预测与训练阶段

主分支在位置 `t` 预测 `t+1`。训练 MTP 时，辅助分支可以额外读取真实的 `t+1`，目标相应地移到 `t+2`。两个分支共用词嵌入及词表头，MTP 的注意力、MoE 和 GR 则有自己的参数。默认辅助损失系数为 0.1。[MTP 实现](../../minifrontier/models/minifrontier1/mtp.py)

<details>
<summary>展开 MTP 的计算图</summary>

```mermaid
flowchart TD
    R[主干最终四流状态 R_t: 4 × 512] --> N[逐流 RMSNorm + 512 → 512 投影]
    E[下一 token 嵌入 E of x_t+1: 512] --> P[512 → 512 投影，广播到四流]
    N --> S[相加：4 × 512]
    P --> S
    S --> A[独立 GR 读写 + dense-only QSA-MLA]
    A --> M[独立 GR 读写 + LatentMoE]
    M --> F[最终 GR 读出：512]
    F --> H[复用主模型词表头]
    H --> O[预测 x_t+2]
```

</details>

P0、P1 用稠密可见的历史训练主干。随后冻结主干，以稠密注意力作教师训练索引器。P2、P3 启用稀疏选择，继续优化语言、索引器和 MTP 损失。各阶段的输入 token 和实际参与语言预测的位置分别计数。[阶段配方](../pretraining-plan.md)

## 运行模型

第一次使用可从 CPU 的微型图文示例开始。它会训练检查点、验证恢复并写出生成所需的词表。研究配置的媒体预算、数据格式和导出命令见 MF1 指南。[CPU 示例](../guides/learning-path.md) · [MF1 操作指南](../guides/minifrontier1.md) · [与 MF1.1 对照](minifrontier11.md)
