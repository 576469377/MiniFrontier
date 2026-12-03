# MiniFrontier

MiniFrontier 是一个面向个人训练实验的 PyTorch 模型库。它提供 Kimi、Qwen、DeepSeek 和 Inkling 的缩比实现，以及项目自行设计的 MF1 多模态架构。你可以在 CPU 上从头训练一个教学模型，也可以用单张 GPU 研究共享层、稀疏注意力和专家路由。

[![MiniFrontier 蓝金色双峰封面](docs/assets/minifrontier-cover.webp)](docs/assets/minifrontier-cover.webp)

[<img src="docs/assets/icon-experiment.svg" alt="" width="18"> 快速开始](#快速开始) · [<img src="docs/assets/icon-source.svg" alt="" width="18"> 模型与参数](#模型家族) · [<img src="docs/assets/icon-multimodal.svg" alt="" width="18"> 使用文档](docs/README.md)

## 快速开始

下面的示例在 CPU 上训练 MiniFrontier1.0 的微型配置。它在本地生成图文样本，完成一次断点恢复，最后保存经过指令微调的权重。需要 Linux、Python 3.11 或更高版本和 uv。[安装说明](docs/guides/installation.md)

```bash
git clone https://github.com/576469377/MiniFrontier.git
cd MiniFrontier
uv sync --locked

OMP_NUM_THREADS=2 MINIFRONTIER_MIN_FREE_GIB=1 \
  uv run minifrontier mf1 quickstart --model-version 1.0 \
    --device cpu --output outputs/mf1-quickstart
```

运行结束后，`outputs/mf1-quickstart/report.json` 列出各阶段的更新次数，`sft/checkpoint.pt` 位于同一输出目录中。[从检查点生成图文回答](docs/guides/learning-path.md#让模型自己回答) · [在单张 GPU 上训练 MiniInkling-2](docs/guides/miniinkling2.md#用梯度累积训练-3303-万参数版)

## 模型家族

| 模型 | 参数量（百万） | 核心机制 |
|---|---:|---|
| [MiniFrontier1.0](docs/models/minifrontier1.md) | 228 | 图文共用解码器，四路 GR 残差与多 token 预测 |
| [MiniFrontier1.1](docs/models/minifrontier11.md) | 211 | 沿用 MF1 的注意力层序，以 Single-Pass mHC 混合四路残差 |
| [MiniKimi-K3](docs/models/minikimik3.md) | 205 | KDA 与 MLA 交替读取上下文，在低维空间执行路由专家 |
| [MiniQwen4](docs/models/miniqwen4.md) | 513 | GDN 递推、QSA 稀疏检索和第 2 层的 n-gram 嵌入 |
| [MiniDeepSeek-V4](docs/models/minideepseekv4.md) | 244 | 滑动窗口注意力与两种压缩历史的读取方式 |
| [MiniDeepSeek-V4.1](docs/models/minideepseekv41.md) | 242 | 跨层共享压缩历史，支持独立训练视觉塔并接入主干 |
| [MiniInkling-2](docs/models/miniinkling2.md) | 1.59 / 24.89 / 33.03 | 中间层跨圈共享权重，通过门控传递上一圈的状态 |

参数量取自各模型页的参考配置。MiniDeepSeek-V4.1 一栏统计文本主干，MiniInkling-2 列出三种容量。各模型页给出配置文件、上游出处和实现差异。

### MF1 架构

两版 MF1 共用图文输入和 16 层注意力主干。每层先执行一种注意力，再运行一个 LatentMoE，为每个 token 选取 32 个路由专家中的 4 个，并运行共享专家。MF1.1 在注意力和专家之间传递四路残差，以及下一次读取所需的系数。

[![（a）文字和视觉输入汇入同一个 16 层解码器。每个八层周期中，三层 KDA 后接 CSA，再经三层 KDA 后接 QSA-MLA。](docs/assets/mf11-decoder.svg)](docs/assets/mf11-decoder.svg)
[![（b）第 4 层注意力用上一个专家子层传入的 a 读取残差 R。本次预测的 C 和 b 用于写回，另一个输出 a′ 供本层专家读入。](docs/assets/mf11-residual-update.svg)](docs/assets/mf11-residual-update.svg)

**图 1　MF1.1 的层序与系数交接。** (a) 每格代表一个独立解码层。第 4、12 层使用 CSA，第 8、16 层使用 QSA-MLA，其余层使用 KDA。(b) 实线是状态，虚线是系数。第 4 层 CSA 用第 3 层专家传来的 `a` 读出四路残差。同时，它从旧残差预测 `C`、`b` 和 `a′`。前两项参与本次写回，`a′` 则沿左侧虚线交给第 4 层专家，用来读取新状态。[实现与公式](docs/models/minifrontier11.md#相邻子层如何交接状态)

<details>
<summary>展开两版模型的完整架构原图</summary>

**MiniFrontier1.1** 采用 Single-Pass mHC，将四路残差的读系数传给下一个子层。[模型说明](docs/models/minifrontier11.md)

[![MiniFrontier1.1 架构。左侧为图文输入和解码层序，右侧为 Single-Pass mHC 的四路残差连接。](docs/assets/minifrontier11-architecture.svg)](docs/assets/minifrontier11-architecture.svg)

**MiniFrontier1.0** 通过 GR 读写四路残差，在主干末端接入多 token 预测头。[模型说明](docs/models/minifrontier1.md)

[![MiniFrontier1.0 架构。GR 连接注意力与专家子层，主干末端接入多 token 预测头。](docs/assets/minifrontier1-detail.svg)](docs/assets/minifrontier1-detail.svg)

[单个解码层](docs/assets/minifrontier1-decoder.svg) · [三种注意力的读写路径](docs/assets/minifrontier1-attention.svg)

</details>

[实验结果](docs/experiments.md) · [V4.1 换图对照](docs/guides/learning-path.md#看图时模型用了什么) · [代码结构](docs/architecture.md) · [贡献指南](.github/CONTRIBUTING.md) · [引用](CITATION.cff) · [许可证](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md)

<p align="center"><img src="docs/assets/minifrontier-mark.svg" width="40" height="40" alt="MiniFrontier 项目标识"></p>
