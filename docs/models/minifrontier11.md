# MiniFrontier1.1

MiniFrontier1.1（MF1.1）沿用 MF1.0 的图文输入、16 层注意力顺序与专家结构，重新设计子层之间传递状态的方式。它以 Single-Pass mHC 汇合四路残差，关闭 MTP 辅助头，并采用分组优化器。研究配置有 210,859,393 个浮点参数，含视觉编码器和全部专家。[研究配置](../../configs/minifrontier11.json) · [模型实现](../../minifrontier/models/minifrontier11/modeling.py)

<a href="../assets/mf11-decoder.svg">
  <picture>
    <source media="(max-width: 650px)" srcset="../assets/mf11-decoder.svg#mobile">
    <img src="../assets/mf11-decoder.svg" width="900" alt="MF1.1 的单个解码层从下往上依次进行注意力与专家计算。右上展开并行工作的共享专家与四个路由专家，右下展开第四层 CSA 如何从局部窗口和压缩块一起读取历史。">
  </picture>
</a>

**图 1　MF1.1 单层及其两个子层。** 左图自下而上，叠片表示四路残差。一次注意力更新 $u$ 写回后，专家子层用新读系数 $a′$ 读取 $R′$，并产生更新 $v$。16 层各自拥有一套参数。第 4、12 层使用 CSA，第 8、16 层使用 QSA-MLA，其余层使用 KDA。[研究配置](../../configs/minifrontier11.json)

右上图中，路由器根据 512 维输入从 32 个专家中选 4 个。被选专家在 256 维空间计算，加权和经 RMSNorm 和升维后，与全宽共享专家的输出相加。右下图给出稀疏阶段的具体例子：320 个同段文本 token 形成 80 个完整块。在最后一个位置，索引器给出 64 个块编号，主注意力取出对应的压缩 KV，与窗口中的 128 个原始 KV 共同参加一次注意力计算，两类位置的分数一起做 softmax。稠密阶段在同一位置使用全部 80 个可见块。[LatentMoE 实现](../../minifrontier/models/minifrontier11/moe.py) · [CSA 实现](../../minifrontier/models/minifrontier11/csa.py)

<details>
<summary>对照 Kimi K3 官方图 2 的低维专家</summary>

[![Kimi K3 官方图 2。左上角展开 Stable LatentMoE，共享专家和路由专家的输出在顶部相加。](../assets/upstream/kimi-k3-architecture.png)](https://github.com/MoonshotAI/Kimi-K3/blob/3cb39dfd32e51c3328e2e4b4af21341247d06c43/k3_tech_report.pdf#page=3)

Moonshot AI 的原图在左上角画出了低维路由与全宽共享专家。沿路由分支往上看，先汇合被选专家的输出，再归一化、升维，最后与共享分支相加。MF1.1 图 1 右上沿用了这一计算顺序，维度和专家数取自本地配置。[Kimi K3 技术报告，图 2](https://github.com/MoonshotAI/Kimi-K3/blob/3cb39dfd32e51c3328e2e4b4af21341247d06c43/k3_tech_report.pdf#page=3) · [图片出处](../assets/upstream/README.md)

</details>

<details>
<summary>展开完整架构原图与注意力层序</summary>

![MF1.1 完整架构。左侧为 16 层注意力的配置，右侧为四路残差的读写。](../assets/minifrontier11-architecture.svg)

输入向量各自复制成四路，首次读取取第一路（`a₀ = e₁`）。第 2 层在注意力前另有一次 n-gram lookup，最后一层传出的系数用于词表投影前的四路读出。[放大原图](../assets/minifrontier11-architecture.svg) · [三种注意力的读取对象](minifrontier1.md#三种注意力如何读取历史)

</details>

## 相邻子层如何交接状态

第 4 层 CSA 从第 3 层专家收到两样东西：四路残差 `R`，以及读取它们的系数 `a`。对单个 token，`R` 的四行各是一个 512 维向量。CSA 用 `a` 把四行读成一个向量，经 RMSNorm 和注意力得到更新 `u`。与此同时，本子层的函数 `g` 从 `R` 计算本次写回的系数 `C` 和 `b`，以及下一子层读入所需的 `a′`。

```text
h         = Rᵀ a
u         = F(RMSNorm(h))
(a′, b, C) = g(R)
R′        = Cᵀ R + b uᵀ
```

[![MF1.1 初始化、零输入时的残差混合矩阵。每列对应一个新状态，第二列展开为四个旧向量的加权和，再加上本次注意力的写回。](../assets/mf11-residual-update.svg)](../assets/mf11-residual-update.svg)

**图 2　一次写回怎样组合四路残差。** 第 2 列给出四个旧向量写入新第 2 路的系数。四项之和是 `m₂`，再加入注意力的贡献 `b₂u`，得到 `r′₂`。左图的数值取自本地模块初始化后的零输入基线。主对角约为 94.79%，其余位置各约为 1.74%。右侧的写回公式适用于任意输入，实际前向按当前残差重新预测系数。[系数计算与写回实现](../../minifrontier/models/minifrontier11/residual.py)

这个初始偏好来自混合矩阵对角线上的偏置 4。代码对矩阵做 20 次 Sinkhorn 归一化，使行和与列和接近 1。在新建的 `SinglePassMHC` 上调用 `coefficients(torch.zeros(4, 512))`，第三个返回值就是图中的矩阵。更新完成后，第 4 层专家按 `R′ᵀa′` 读取新状态。[解码层前向](../../minifrontier/models/minifrontier11/modeling.py) · [DeepSeek-V4.1 报告式（6）](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS1)

## 与 MF1.0 的版本差异

| 项目 | MF1.0 | MF1.1 |
|---|---|---|
| 四路残差 | GR 用逐通道门读取，再将子层结果分别加回各路 | mHC 传递读系数，并用矩阵混合旧状态 |
| 主干训练目标 | 下一 token 预测和一个 MTP 辅助预测头 | 下一 token 预测 |
| 优化器 | AdamW | 矩阵用 Muon，嵌入、输出及 lookup 表用 Sinkhorn 更新，其他参数用 AdamW |
| 总浮点参数 | 228,235,809 | 210,859,393 |

两版的视觉塔与语言宽度相同，可复用词表、已编码的样本和像素。模型结构、优化器与参数状态各自独立。比较这两个版本的最终得分时，残差连接、辅助目标与优化器是同时变化的三个因素。[数据复用](../../minifrontier/data/minifrontier1_components.py) · [优化器实现](../../minifrontier/training/v41_optim.py)

## 从配置到训练

以下命令显示 MF1.1 的阶段、预算和配置，可以在 CPU 上运行。

```bash
uv run minifrontier mf1 recipe --model-version 1.1
```

P0、P1 用稠密历史进行图文联合预训练。索引器阶段冻结其余参数，按输入位置计量。P2、P3 用稀疏注意力继续训练，语言损失按受监督 token 计量。进入训练和恢复时，`--model-version 1.1` 选择这个版本的配置与检查点。[训练与恢复](../guides/minifrontier1.md) · [阶段配方](../pretraining-plan.md) · [设计来源](../training-strategies/2026-09-14/07-v41-mf11-implementation-and-training.md)
