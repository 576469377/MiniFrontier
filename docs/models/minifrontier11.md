# MiniFrontier1.1

MiniFrontier1.1（MF1.1）沿用 MF1.0 的图文输入、16 层注意力顺序与专家结构，重新设计子层之间传递状态的方式。它以 Single-Pass mHC 汇合四路残差，关闭 MTP 辅助头，并采用分组优化器。研究配置有 210,859,393 个浮点参数，含视觉编码器和全部专家。[研究配置](../../configs/minifrontier11.json) · [模型实现](../../minifrontier/models/minifrontier11/modeling.py)

![MF1.1 全图。文本与视觉进入四路残差，Single-Pass mHC 将读系数从注意力传给前馈子层，再传到下一层。](../assets/minifrontier11-architecture.svg)

读图时先看左侧层序。第 4、12 层使用 CSA 读取压缩历史，第 8、16 层使用 QSA-MLA 检索原始位置，其余 12 层使用 KDA 更新递推状态。每层都接一个 32 选 4 的 LatentMoE 和一个共享专家。右侧的 mHC 展开图说明这些子层怎样共享和更新四路状态。[放大原图](../assets/minifrontier11-architecture.svg) · [三种注意力的读取对象](minifrontier1.md#三种注意力如何读取历史)

## 相邻子层如何交接状态

假设当前调用的是注意力子层。它拿到四路残差 `R`，以及上一子层交来的四个读系数 `pre_in`。输入是四路状态的加权和，经 RMSNorm 后送入注意力。同时，本层从 `R` 计算四个下一次读系数、四个写系数与一个 4 × 4 混合矩阵。写系数将注意力输出注入残差，混合矩阵重组各路旧状态。新状态与新读系数一同交给紧随其后的 MoE。

```text
h         = RMSNorm(Σᵢ pre_in[i] × R[i])
u         = Attention(h)
R_next[j] = Σᵢ C[i,j] × R[i] + post[j] × u
```

`C` 经 20 次 Sinkhorn 归一化，其行和与列和接近 1。MoE 同样把自己的读系数传给下一层的注意力。首层先读第一路状态，末层用传出的系数完成最终汇合。[系数计算与读写方向](../../minifrontier/models/minifrontier11/residual.py)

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
