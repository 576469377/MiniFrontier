# MiniFrontier

MiniFrontier 把前沿语言模型和多模态模型缩小到个人可以训练的规模。七个模型版本都有可读的 PyTorch 实现。你可以改一段计算、从随机权重开始训练，再用同一批留出样本看这项改动带来了什么。

## 从 MiniInkling-2 开始

一个词在模型里可以多次经过同一组层。159 万参数的教学版只有四个物理层，中间两层走三圈，所以每个词一共经历八次层计算。较大的 2,489 万参数版本也能在一张 RTX 3090 上训练：每批两条、每条 128 个位置时，进程实测占用约 1.27 GiB。[模型结构与配置](docs/models/miniinkling2.md) · [训练记录与验证曲线](docs/experiments/miniinkling2-training.md)

![教学版单个 token 的路径。先走第 1 层，依次把第 2、3 层走三遍，最后走第 4 层，共八次层调用。](docs/assets/miniinkling2-loop-path.png)

首次使用可以直接克隆包含 MiniInkling-2 的分支。

```bash
git clone --branch work/miniinkling-2 --single-branch https://github.com/576469377/MiniFrontier.git
cd MiniFrontier
```

在仓库根目录运行下面四行。第一次会下载固定版本的公开文本，后续训练可以离线。最后打开终端显示的地址，在检查点页面试一段文本续写。同一地址的 `/handbook` 可以切换圈数，查看同一组层如何重复计算。

```bash
uv sync --locked
uv run minifrontier inkling2 prepare --public-sample --output outputs/inkling/data
OMP_NUM_THREADS=2 uv run minifrontier inkling2 train --config configs/miniinkling2-teaching.json --data outputs/inkling/data --output outputs/inkling/run --device cpu --batch-size 2 --sequence-length 128 --steps 20 --checkpoint-every 10
uv run minifrontier demo --root outputs/inkling --default-stage latest --device cpu
```

仅用 CPU 时，可以单独安装 PyTorch 的 CPU 版本，省去 CUDA 运行库下载。[纯 CPU 安装步骤](docs/models/miniinkling2.md#只安装-cpu-运行环境)

| 想亲手做什么 | 从哪里开始 |
|---|---|
| 搭建单卡模型、恢复训练、用自己的文本 | [MiniInkling-2 个人训练指南](docs/models/miniinkling2.md) |
| 看 3,303 万参数版怎样在一张 3090 上续训到第 256 步 | [实测显存、完整 WikiText-2 与中英语法评测](docs/experiments/miniinkling2-training.md#3303-万参数版在一张-3090-上续训) |
| 看循环结构图、读训练与评测对照 | [交互手册 HTML，下载后可离线打开](minifrontier/inference/web/handbook.html) |
| 复核不同圈数和训练预算的实测差异 | [MiniInkling-2 实验记录](docs/experiments/miniinkling2-training.md) |
| 训练图文模型，观察换图后回答是否变化 | [从一条样本追到一次回答](docs/guides/learning-path.md) |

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

这张图来自训练集。要检验模型能否识别新图，可按学习路线换用留出集、固定问题并交换两张图。重复运行 quickstart 时使用新的输出目录。[学习路线](docs/guides/learning-path.md) · [MF1 训练与导出](docs/guides/minifrontier1.md)

## 模型家族

| 模型与结构图 | 研究配置参数量 | 可以研究什么 |
|---|---:|---|
| [MiniInkling-2](docs/models/miniinkling2.md) | 33.0M 文本参考配置，1.59M 教学配置 | 共享权重的中间层如何循环三遍，跨圈消息与缓存怎样工作 |
| [MiniFrontier1.0](docs/models/minifrontier1.md) | 228M | 递推注意力、压缩历史、稀疏检索与多 token 预测怎样组合 |
| [MiniFrontier1.1](docs/models/minifrontier11.md) | 211M | 更换残差连接并关闭主干多 token 预测后，模型如何传递信息 |
| [MiniDeepSeek-V4](docs/models/minideepseekv4.md) | 244M | 滑动窗口与压缩注意力怎样共用上下文 |
| [MiniDeepSeek-V4.1](docs/models/minideepseekv41.md) | 242M 文本主干 | 跨层共享读取，以及接入视觉编码器后的图文生成 |
| [MiniQwen4](docs/models/miniqwen4.md) | 513M | 递推网络、稀疏注意力与专家路由如何分工 |
| [MiniKimi-K3](docs/models/minikimik3.md) | 205M | KDA、MLA 与潜在空间专家怎样处理长序列 |

参数量按各页所列研究配置统计。MF1.0 和 MF1.1 是本项目的组合架构；其余五项给出上游出处与本地缩比实现。MiniQwen4 沿用参考源码的 `qwen4_exp` 命名。[配置目录](configs) · [上游代码与模型来源](THIRD_PARTY_NOTICES.md)

## 怎样判断模型学会了什么？

给同一个问题换一张图，答案会跟着变吗？模型学会停下来以后，能不能答对新问题？学习路线用同一批留出题对比训练前后的原始回答。[换图实验](docs/guides/learning-path.md#看图时模型用了什么) · [短答补训](docs/guides/learning-path.md#短答数据能改变什么) · [与 MiniMind 的对照](docs/guides/learning-path.md#同一批对话训练一遍后)

在 MiniInkling-2 的同预算对照中，单圈和三圈模型以相同初始参数读取了相同的 208 万个预测位置。每个词多经过四次层计算后，WikiText-2 的预测成本从 2.739 降到 2.727 bits/byte，完整 BLiMP 的语法偏好准确率从 52.59% 降到 51.79%。[一圈与三圈的完整对照](docs/experiments/miniinkling2-training.md#同样的数据训练一圈还是三圈) · [中文 SLING](docs/experiments/miniinkling2-chinese.md)

## 开发与引用

[代码目录](docs/architecture.md) · [贡献指南](CONTRIBUTING.md) · [引用信息](CITATION.cff) · [代码许可](LICENSE) · [上游代码与数据许可](THIRD_PARTY_NOTICES.md)
