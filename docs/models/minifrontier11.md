# MiniFrontier1.1

MiniFrontier1.1（MF1.1）沿用 MF1.0 的图文输入、16 层注意力顺序与专家结构，重新设计子层之间传递状态的方式。它以 Single-Pass mHC 汇合四路残差，关闭 MTP 辅助头，并采用分组优化器。研究配置有 210,859,393 个浮点参数，含视觉编码器和全部专家。[研究配置](../../configs/minifrontier11.json) · [模型实现](../../minifrontier/models/minifrontier11/modeling.py)

[![（a）两种输入按位置合并，每层依次执行注意力和专家。下方每格给出一个独立层的层号和注意力类型。](../assets/mf11-decoder.svg)](../assets/mf11-decoder.svg)
[![（b）第 4 层 CSA 的 Single-Pass mHC。传入的 a 决定本层读什么，预测的 a′ 交给下一子层。](../assets/mf11-residual-update.svg)](../assets/mf11-residual-update.svg)

**图 1　MF1.1 解码器。** (a) 每个文字或视觉向量复制为四路，模型第一次读出仅取第一路（`a₀ = e₁`）。第 2 层在注意力前还有一次 n-gram lookup。(b) 以第 4 层为例，实线表示状态，虚线表示系数。CSA 使用上一子层传入的 `a`，同时从 `R` 预测本次写回的系数与下一次读取所用的 `a′`。图底的专家子层将 `a′` 作用于更新后的状态。

<details>
<summary>展开完整架构原图与注意力层序</summary>

![MF1.1 完整架构。左侧为 16 层注意力的配置，右侧为四路残差的读写。](../assets/minifrontier11-architecture.svg)

第 4、12 层使用 CSA，第 8、16 层使用 QSA-MLA，其余 12 层使用 KDA。每层都接一个 32 选 4 的 LatentMoE 和一个共享专家。[放大原图](../assets/minifrontier11-architecture.svg) · [三种注意力的读取对象](minifrontier1.md#三种注意力如何读取历史)

</details>

## 相邻子层如何交接状态

以图 1b 的注意力子层为例。对一个 token，令四个残差向量分别占 `R` 的一行，因而 `R` 的形状为 4 × 512。上个子层传来的四个读系数组成列向量 `a`。本层用它对四行加权求和，经 RMSNorm 和注意力计算得到 512 维更新 `u`。

```text
h         = Rᵀ a
u         = F(RMSNorm(h))
(a′, b, C) = g(R)
R′        = Cᵀ R + b uᵀ
```

`g` 是本子层的系数函数。若把第 `i` 路旧向量记为 `rᵢ`，则第 2 路从矩阵 `C` 的第二列取系数，混合结果为 `m₂ = C₁₂ r₁ + C₂₂ r₂ + C₃₂ r₃ + C₄₂ r₄`。本层只计算一次注意力更新 `u`，四个目标各有一个写系数，第二路得到 `r′₂ = m₂ + b₂ u`。下一个专家子层同时接收 `R′` 和读系数 `a′`，用自己的系数函数继续更新。代码中 `a`、`a′` 和 `b` 分别对应 `pre_mix`、本次计算产生的下次读系数和 `post`。

`C` 经 20 次 Sinkhorn 归一化，其行和与列和接近 1。首层先读第一路状态，末层用传出的系数完成最终汇合。[系数计算与读写方向](../../minifrontier/models/minifrontier11/residual.py) · [DeepSeek-V4.1 报告 §2.4.1，式（6）](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS1)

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
