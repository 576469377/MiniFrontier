# MiniInkling-2

MiniInkling-2 用较小的 PyTorch 模型实现 Inkling 2 Mini 的深度循环。模型在生成一个 token 时，多次调用同一组中间层。前一圈的表示经过可学习的门进入下一圈，模型通过训练决定保留多少信息。[交互手册](../../minifrontier/inference/web/handbook.html) · [上游架构](https://thinkingmachines.ai/news/inkling-2-mini/) · [固定版本与实现来源](../../minifrontier/models/miniinkling2/SOURCES.md)

## 从一次前向看结构

![共享中间层的实际计算路径，三个金色行共用第 2 层和第 3 层的权重。](../assets/miniinkling2-loop-path.png)

| 配置 | 文本参数 | 词表 | 前置层 + 共享中间层 × 圈数 + 输出层 | 每个 token 的层调用次数 |
|---|---:|---:|---|---:|
| 上游 Inkling 2 Mini | 见上游模型卡 | 上游词表 | 6 + 12 × 3 + 6 | 48 |
| [教学版](../../configs/miniinkling2-teaching.json) | 1,589,952 | 4,096 | 1 + 2 × 3 + 1 | 8 |
| [单卡 12 层版](../../configs/miniinkling2-24m.json) | 24,889,600 | 4,096 | 3 + 6 × 3 + 3 | 24 |
| [完整参考配置](../../configs/miniinkling2.json) | 33,032,448 | 20,000 | 3 + 6 × 3 + 3 | 24 |

三份本地配置都能从随机权重开始。教学版适合跟读一次前向；两个 12 层版有相同的计算路径，词表大小改变了输入嵌入和输出层的参数量。增加圈数会多做前向与反向计算，各圈的激活也会占用显存。

在前向中找到 `run_layers`。先把前置层的结果保存下来，每一圈从这个结果进入中间块。第二、三圈另外读取上一圈中间块的输出，分别送给 Q、K、V 和专家网络的消息门。生成时每次访问中间层都有单独的键值和卷积状态。用同一段文本比较整段前向和逐词前向，是检查缓存是否串圈的一种办法。[循环与消息门](../../minifrontier/models/miniinkling2/modeling.py) · [缓存](../../minifrontier/models/miniinkling2/cache.py) · [验证用例](../../tests/test_miniinkling2.py)

[单卡与双卡运行记录、其他六个基座的恢复点](../experiments/miniinkling2-training.md)

## 在个人机器上训练

在仓库根目录运行以下命令。示例从已固定版本的公开 MiniMind 语料读取 4,096 行，按文档划分训练和验证集，分词器只看训练文本。分词、训练与恢复都可以用 CPU 完成。第一次准备或下载评测数据需要网络。

```bash
uv sync --locked
uv run minifrontier inkling2 prepare --public-sample --output outputs/inkling-public/data
uv run minifrontier inkling2 train --config configs/miniinkling2-teaching.json \
  --data outputs/inkling-public/data --output outputs/inkling-public/run \
  --device cpu --batch-size 2 --sequence-length 128 --steps 20 --checkpoint-every 10
uv run minifrontier inkling2 train --config configs/miniinkling2-teaching.json \
  --data outputs/inkling-public/data --output outputs/inkling-public/run \
  --device cpu --batch-size 2 --sequence-length 128 --steps 40 --checkpoint-every 10 --resume
```

CPU 或单卡运行 `inkling2 train` 时，每次写检查点都会为待写文件估算空间，并额外保留 1 GiB。需要留出更多空间时，可在命令前加 `MINIFRONTIER_MIN_FREE_GIB=10`。

`--steps 40` 表示累计完成 40 次更新。每次保存写入新的临时文件，再原子替换同一个 `latest.pt`。它包含模型、优化器、每个进程的随机数状态和样本游标。同目录的 `tokenizer.json` 用于推理和评测。运行状态保存在 `status.json`。可以把训练和验证 JSONL 交给 `prepare --train-jsonl TRAIN --val-jsonl VAL`，每行提供一个 `text` 字段。小语料实际得到的词表大小见 `manifest.json`，需要与训练配置中的 `vocab_size` 一致。

从 GitHub 重新克隆并安装锁定依赖后，这两段 CPU 训练累计预测了 10,160 个位置。固定验证 NLL 从第 20 步的 7.966 降到第 40 步的 7.651。这时给出“研究发现”让模型贪心续写，它仍然只会重复句号。

```bash
uv run minifrontier generate --device cpu --completion --temperature 0 \
  --checkpoint outputs/inkling-public/run/latest.pt --prompt '研究发现' --max-new-tokens 24
uv run minifrontier demo --root outputs/inkling-public --default-stage latest
```

打开终端显示的地址，可以查看当前权重和生成记录。同一地址的 `/handbook` 提供交互式结构图；也可以直接在浏览器打开仓库中的 [handbook.html](../../minifrontier/inference/web/handbook.html)。

### 只安装 CPU 运行环境

仅有 CPU 的 Linux 机器可以使用单独的虚拟环境。下面的安装方式在 x86-64、Python 3.13 上实际完成过教学版的 20 步训练和文本生成，安装的 PyTorch 版本为 `2.13.0+cpu`。

```bash
uv venv .venv-cpu
uv pip install --python .venv-cpu/bin/python --torch-backend cpu -e . 'torch==2.13.0'
.venv-cpu/bin/minifrontier inkling2 prepare --public-sample --output outputs/inkling-cpu/data
OMP_NUM_THREADS=2 .venv-cpu/bin/minifrontier inkling2 train \
  --config configs/miniinkling2-teaching.json --data outputs/inkling-cpu/data \
  --output outputs/inkling-cpu/run --device cpu --batch-size 2 \
  --sequence-length 128 --steps 20 --checkpoint-every 10
```

其余示例中的 `uv run minifrontier` 也可以换成 `.venv-cpu/bin/minifrontier` 来使用这个环境。[uv 的 PyTorch 安装指南](https://docs.astral.sh/uv/guides/integration/pytorch/)

### 在一张消费级显卡上运行 12 层版

复用上面准备好的 4,096 词表数据，换一个训练目录。下面的例子从随机权重更新 64 步，在第 32、64 步各保存一次。相同形状的正式单卡续训在 RTX 3090 上观测到约 1.27 GiB 进程显存；不同 PyTorch、CUDA 环境和序列长度会改变这个数。

```bash
uv run minifrontier inkling2 train --config configs/miniinkling2-24m.json \
  --data outputs/inkling-public/data --output outputs/inkling-public/run-24m \
  --device cuda --precision bf16 --batch-size 2 --sequence-length 128 \
  --steps 64 --checkpoint-every 32
```

继续训练时保留本条命令的配置、词表和批量，例如把目标步数改为 128 并添加 `--resume`。

### 用梯度累积训练 3,303 万参数版

这个版本每次更新使用 48 条、每条 256 个位置的序列。一张 RTX 3090 可以每次放入 16 条，连续三次反向传播，再更新一次权重。每步共预测 48 × 255 = 12,240 个位置。在实际续训中 PyTorch 峰值分配了 8.95 GiB 显存，峰值预留为 9.47 GiB。下面给公开语料单独准备 20,000 词表，训练的步数可以按时间调整。

```bash
uv run minifrontier inkling2 prepare --public-sample --vocab-size 20000 \
  --sequence-length 256 --output outputs/inkling-public/data-20k
uv run minifrontier inkling2 train --config configs/miniinkling2.json \
  --data outputs/inkling-public/data-20k --output outputs/inkling-public/run-33m \
  --device cuda --precision bf16 --batch-size 16 --accumulation-steps 3 \
  --sequence-length 256 --validation-samples 48 --steps 32 --checkpoint-every 16
```

正式实验使用另一份中英双语归档，从三张卡的第 128 步迁移到一张卡，延续原有样本顺序和 AdamW 状态。要使用同一数据配方，数据准备时指定 `--corpus-root "$CORPUS" --corpus-scale 4 --vocab-size 20000 --sequence-length 256`，再用同一训练命令读取生成的数据。[第 256 步的损失、显存和中英文评测](../experiments/miniinkling2-training.md#3303-万参数版在一张-3090-上续训)

## 用三个外部基准检验训练

| 基准 | 输入和计分方式 | 适合回答的问题 |
|---|---|---|
| WikiText-2 raw | 完整英语测试文本，计算每个 UTF-8 字节的预测成本，越低越好 | 模型给独立文章分配的概率有没有提高？ |
| BLiMP | 67,000 对英语句子，比较整句对数概率，统计可接受句胜率 | 哪些英语语法偏好改善，哪些退步？ |
| SLING 固定子集 | 2,432 对普通话句子，分别报告九类现象等权和全部句对等权的胜率 | 中文训练有没有改善量词、体标记、指代等具体能力？ |

同一模型训练前后的成绩配对阅读。三圈教学版在完整 WikiText-2 上从 4.323 降到 2.727 bits/byte。SLING 按现象平均从 50.35% 升到 57.87%，按所有题平均却从 58.31% 降到 50.70%。两种平均使用的权重不同，逐类阅读才能看到哪些现象拖低了逐题结果。[英文结果与曲线](../experiments/miniinkling2-training.md) · [中文样本、两种平均与复现命令](../experiments/miniinkling2-chinese.md)

BLiMP 提供语法正确与有缺陷的英语最小句对。固定模型、词表和句对，逐句累加 next-token 对数概率。分数是正确句严格高于错误句的比例。默认评测完整 67 个范式、67,000 对句子。用 `--suite agreement` 选择两个预先登记的语法范式。另一个独立指标是 WikiText-2 raw 测试集的 bits/byte，使用 `--suite wikitext` 并先运行 `uv sync --extra data`。[作者数据](https://github.com/alexwarstadt/blimp)

```bash
uv run minifrontier inkling2 evaluate --device cpu \
  --checkpoint outputs/inkling-public/run/latest.pt --tokenizer outputs/inkling-public/run/tokenizer.json \
  --data-dir outputs/inkling-public/blimp --output outputs/inkling-public/result.json \
  --check-corpus outputs/inkling-public/data/pretrain.train.jsonl \
  --check-corpus outputs/inkling-public/data/pretrain.val.jsonl
```

在同一评测命令上增加 `--initial-seed 42` 并换一个输出文件，可以从相同配置重建训练前的随机基线。`--loop-passes 1` 可用同一份权重测试单圈推理。[本轮完整评测结果](../experiments/miniinkling2-benchmarks.json)

## 用自己的数据比较一圈和三圈

先按上面的命令准备数据。在新目录分别训练两份权重，只修改 `loop_num_passes`。两条命令共用相同的分词器、训练顺序、全局批量和更新数。下面用 40 步验证流程；本项目正式教学对照的预算是每组 2,048 步。

```bash
mkdir -p outputs/inkling-public/loops
python - <<'CONFIG'
import json
from pathlib import Path

base = json.loads(Path("configs/miniinkling2-teaching.json").read_text())
for passes in (1, 3):
    config = dict(base, loop_num_passes=passes)
    Path(f"outputs/inkling-public/loops/passes-{passes}.json").write_text(json.dumps(config))
CONFIG
for passes in 1 3; do
  OMP_NUM_THREADS=2 uv run minifrontier inkling2 train \
    --config "outputs/inkling-public/loops/passes-$passes.json" \
    --data outputs/inkling-public/data --output "outputs/inkling-public/loops/run-$passes" \
    --device cpu --batch-size 2 --sequence-length 128 --seed 42 --steps 40 --checkpoint-every 20
done
```

用上面的 `evaluate` 分别加载两份 `latest.pt`，为每套权重选择不同结果文件。比较各自训练、各自推理的结果时，让模型采用检查点保存的默认圈数。若给一份三圈训练的权重指定 `--loop-passes 1`，测到的则是同一权重临时减少推理计算后的变化。

## 视觉输入

可选视觉塔有独立的图像分块、位置编码和图文投影。带视觉塔的检查点可以通过 `minifrontier generate --image PATH` 输入一张图，图文模板和剩余上下文共同决定可用的图像 token 数。教学文本配置关闭视觉塔。图像前向、特征对照和受训模型的视觉能力分别记录。[图像处理](../../minifrontier/models/miniinkling2/processing.py) · [视觉塔](../../minifrontier/models/miniinkling2/vision.py)

手册的章节导航、图旁解释和逐项实验记录参考 [MoE 训练手册](https://huggingface.co/spaces/huggingface/moe-blogpost) 与[简体中文版](https://huggingface.co/spaces/fat-pig/moe-blogpost-zh#s-1)。页面排版参考 Anthropic 的 [Frontend Design](https://github.com/anthropics/skills/tree/main/skills/frontend-design)。
