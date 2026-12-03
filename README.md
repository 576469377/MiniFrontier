[![MiniFrontier，蓝绿色与金色的折纸双峰](docs/assets/minifrontier-cover.webp)](docs/assets/minifrontier-cover.webp)

# 小规模语言与多模态模型的实现和训练

MiniFrontier 把前沿模型的架构缩小到个人能用 PyTorch 搭建和训练的规模。你可以从一条图文样本出发，查看它怎样变成 token、哪些位置参与计算损失，再从检查点生成回答。七个模型版本共用实验工具，也保留各自的架构实现。

[<img src="docs/assets/icon-source.svg" width="18" alt=""> 模型家族](#模型家族) · [<img src="docs/assets/icon-experiment.svg" width="18" alt=""> CPU 入门](#快速开始) · [<img src="docs/assets/icon-multimodal.svg" width="18" alt=""> 换图实验](#怎样判断模型学会了什么) · [文档](docs/README.md)

## MF1 架构

一张图和一句话怎样进入同一个模型？从图上方的两个输入开始读。文字经过词嵌入，图像经过视觉编码器。两条路径在进入第一个 Decoder 层之前汇合，此后共享同一套 16 层主干。

[![MF1.1 结构图。文本与视觉特征汇入四路残差，经过 KDA、CSA、QSA-MLA 和 LatentMoE。](docs/assets/minifrontier11-architecture.svg)](docs/assets/minifrontier11-architecture.svg)

**图 1 · MiniFrontier1.1。** 顺着左侧的层序往下看，第 4、12 层压缩历史，第 8、16 层检索历史，其余层用 KDA 递推。右侧的 Single-Pass mHC 展开了相邻子层如何交接四路状态。[模型说明](docs/models/minifrontier11.md) · [放大原图](docs/assets/minifrontier11-architecture.svg)

<details>
<summary><strong>展开 MiniFrontier1.0 的原图，对照另一种残差连接</strong></summary>

[![MF1.0 的 228M 结构。16 层注意力与 LatentMoE 通过四路 GR 读写状态，输出端分出 MTP 辅助预测头。](docs/assets/minifrontier1-detail.svg)](docs/assets/minifrontier1-detail.svg)

**图 2 · MiniFrontier1.0。** 两个版本保留同样的注意力层序。看图中每一层的 GR 读写，再沿底部的虚线找到多 token 预测头，就能看到这一版与图 1 的两处区别。[完整结构图](docs/assets/minifrontier1-detail.svg) · [单层 Decoder 展开图](docs/assets/minifrontier1-decoder.svg) · [三种注意力如何读取历史](docs/assets/minifrontier1-attention.svg)

</details>

## 模型家族

| 模型与参数量 | 可以研究什么 |
|---|---|
| [MiniFrontier1.0](docs/models/minifrontier1.md)<br>228M | 递推注意力、压缩历史、稀疏检索与多 token 预测怎样组合 |
| [MiniFrontier1.1](docs/models/minifrontier11.md)<br>211M | 更换残差连接并关闭主干多 token 预测后，模型如何传递信息 |
| [MiniDeepSeek-V4](docs/models/minideepseekv4.md)<br>244M | 滑动窗口与压缩注意力怎样共用上下文 |
| [MiniDeepSeek-V4.1](docs/models/minideepseekv41.md)<br>242M 文本主干 | 跨层共享读取，以及接入视觉编码器后的图文生成 |
| [MiniQwen4](docs/models/miniqwen4.md)<br>513M | 递推网络、稀疏注意力与专家路由如何分工 |
| [MiniKimi-K3](docs/models/minikimik3.md)<br>205M | KDA、MLA 与潜在空间专家怎样处理长序列 |
| [MiniInkling-2](docs/models/miniinkling2.md)<br>1.59M / 24.89M / 33.03M | 一组中间层循环三遍，增加的计算怎样影响文本预测 |

MF1.0 和 MF1.1 是本项目的组合架构。其余五项给出上游出处与本地缩比实现。参数量按各页所列配置统计。[配置目录](configs) · [上游报告原图](docs/assets/upstream/README.md) · [代码与模型来源](THIRD_PARTY_NOTICES.md)

## 快速开始

在 Linux 和 Python 3.11+ 环境安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，运行下面的 MF1.0 教学实验。数据由本地程序生成，使用 CPU 即可完成。

```bash
git clone https://github.com/576469377/MiniFrontier.git
cd MiniFrontier
uv sync --locked --extra dev
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MINIFRONTIER_MIN_FREE_GIB=1 \
  uv run minifrontier mf1 quickstart --model-version 1.0 \
    --device cpu --output outputs/mf1-quickstart
```

打开 `outputs/mf1-quickstart/report.json` 查看各阶段、更新次数和保存的检查点。再给刚训练的权重一张图片，看看它生成了什么。

```bash
uv run minifrontier mf1 generate \
  --checkpoint outputs/mf1-quickstart/sft/checkpoint.pt \
  --prompt 'Color?' --image outputs/mf1-quickstart/data/media/train-32-0.png \
  --max-new-tokens 12 --temperature 0 --device cpu
```

这张 16 × 16 的图来自训练集。在上面的 CPU 示例中，返回值显示 `vision_tokens: 4`，模型第一步就生成了结束符（`termination: "eos"`），所以 `text` 为空。可以沿着学习路线检查参与损失的位置，再用一对留出图片测试回答会不会改变。[从一条样本追到一次回答](docs/guides/learning-path.md) · [MF1 训练与导出](docs/guides/minifrontier1.md)

想研究循环深度，可以从 MiniInkling-2 的 159 万参数 CPU 教学版开始，再用单张显卡训练 12 层版本。手册里可以切换圈数，看同一组权重在哪几步被再次调用。[个人训练指南](docs/models/miniinkling2.md) · [离线交互手册](minifrontier/inference/web/handbook.html)

## 怎样判断模型学会了什么？

给同一个问题换一张图，答案会跟着变吗？下面是 MiniDeepSeek-V4.1 在两张留出图片上的实际回答。同一个检查点读了两次相同的问题，解码设置也相同。

[![左图为黄色圆，右图为红色圆。模型对两张图都回答了红色。](docs/assets/v41-image-swap-example.png)](docs/assets/v41-image-swap-example.png)

**图 3 · 保持问题不变，只换图片。** 第 8,665 步，模型在右图答对了。把左图放进来，它仍然答「红色」。这对样本说明，只看答对的那一次，很难判断模型是否真的用了图像。完整实验用配对留出题比较了颜色、数量、位置和 OCR。[换图方法与整组成绩](docs/guides/learning-path.md#看图时模型用了什么)

对语言模型也可以只改一个条件。MiniInkling-2 的两份教学模型用相同的初始权重，按相同顺序读了 208 万个预测位置。改为三圈后，英语文章的预测成本略有下降，完整 BLiMP 的 67,000 对语法题却少答对 535 对。[一圈与三圈的训练曲线和分项结果](docs/experiments/miniinkling2-training.md#同样的数据训练一圈还是三圈)

## 文档与开发

[代码目录](docs/architecture.md) · [当前实验](docs/experiments.md) · [历史档案](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/archive/README.md) · [贡献指南](.github/CONTRIBUTING.md) · [引用信息](CITATION.cff) · [代码许可](LICENSE)

<p align="center"><img src="docs/assets/minifrontier-mark.svg" width="40" height="40" alt="MiniFrontier 项目标识"></p>
