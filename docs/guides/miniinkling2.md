# 训练 MiniInkling-2

从一份公开文本样本出发，在 CPU 上训练 159 万参数的循环语言模型。训练结束后，你会得到一个分词器、一份可恢复的检查点，以及可以在本地评测的模型。两种更大的配置可以沿用相同流程在单张显卡上运行。[模型结构与配置](../models/miniinkling2.md) · [循环深度对照结果](../experiments/miniinkling2-training.md)

## 在个人机器上训练

在仓库根目录安装依赖并准备示例数据。第一次运行 `prepare` 会下载固定版本 MiniMind 语料的前 4,096 行，按文档去重并划分训练集与验证集。BPE 分词器仅使用训练文本。它与编码数据一起写入 `outputs/inkling-public/data`。

```bash
uv sync --locked
uv run minifrontier inkling2 prepare --public-sample --output outputs/inkling-public/data
```

以下命令每批读取两条长度为 128 的序列，更新 20 步，每 10 步保存一次。后续命令沿用这份分词器和运行目录。

```bash
uv run minifrontier inkling2 train --config configs/miniinkling2-teaching.json \
  --data outputs/inkling-public/data --output outputs/inkling-public/run \
  --device cpu --batch-size 2 --sequence-length 128 --steps 20 --checkpoint-every 10
```

### 恢复到第 40 步

把累计目标改为 40 并加上 `--resume`。训练器从第 20 步的模型、AdamW 状态、随机数状态和样本游标继续。检查点写完后原子替换同一个 `latest.pt`。CPU 与单卡训练默认在写入后为磁盘留出 1 GiB，可用 `MINIFRONTIER_MIN_FREE_GIB` 调整。[训练与滚动保存](../../minifrontier/training/miniinkling2.py)

```bash
uv run minifrontier inkling2 train --config configs/miniinkling2-teaching.json \
  --data outputs/inkling-public/data --output outputs/inkling-public/run \
  --device cpu --batch-size 2 --sequence-length 128 --steps 40 --checkpoint-every 10 --resume
```

查看 `run/status.json` 中的步数和验证损失，然后载入 `run/latest.pt` 续写。40 步只训练了 10,160 个预测位置。公开样本上的一次 CPU 运行中，第 20、40 步的验证 NLL 分别为 7.966 和 7.651，模型贪心续写“研究发现”时仍重复输出句号。

```bash
uv run minifrontier generate --device cpu --completion --temperature 0 \
  --checkpoint outputs/inkling-public/run/latest.pt --prompt '研究发现' --max-new-tokens 24
uv run minifrontier demo --root outputs/inkling-public --device cpu --default-stage latest
```

打开终端显示的本地地址即可选取检查点和输入提示词。同一地址的 `/handbook` 展示交互式结构图。

### 只安装 CPU 运行环境

在仅使用 CPU 的 Linux 机器上，可以改用单独的环境安装 PyTorch CPU 版。以下方式已在 x86-64、Python 3.13 上运行过。

```bash
uv venv .venv-cpu
uv pip install --python .venv-cpu/bin/python --torch-backend cpu -e . 'torch==2.13.0'
```

从准备数据开始，将命令开头的 `uv run minifrontier` 换为 `.venv-cpu/bin/minifrontier`。CPU 线程数可用 `OMP_NUM_THREADS=2` 指定。[uv 的 PyTorch 安装指南](https://docs.astral.sh/uv/guides/integration/pytorch/)

### 在一张消费级显卡上运行 12 层版

2,489 万参数版与教学版使用相同大小的词表，可以直接复用示例数据。下面的命令使用 BF16，在第 32、64 步滚动保存。在 RTX 3090、同样的批量与序列长度下，一次单卡续训的 PyTorch 峰值张量分配为 858 MiB。[单卡续训的测量](../experiments/miniinkling2-training.md#将-12-层版从双卡接到单卡)

```bash
uv run minifrontier inkling2 train --config configs/miniinkling2-24m.json \
  --data outputs/inkling-public/data --output outputs/inkling-public/run-24m \
  --device cuda --precision bf16 --batch-size 2 --sequence-length 128 \
  --steps 64 --checkpoint-every 32
```

### 用梯度累积训练 3,303 万参数版

完整词表版需要重新准备 20,000 项词表。下面每次送入 16 条长度为 256 的序列，累积三次梯度后更新一次，每步预测 48 × 255 = 12,240 个位置。同样批量的正式单卡续训在 RTX 3090 上测得峰值张量分配为 8.95 GiB，分配器峰值预留为 9.47 GiB。[单卡显存与验证结果](../experiments/miniinkling2-training.md#3303-万参数版在一张-3090-上续训)

```bash
uv run minifrontier inkling2 prepare --public-sample --vocab-size 20000 \
  --sequence-length 256 --output outputs/inkling-public/data-20k
uv run minifrontier inkling2 train --config configs/miniinkling2.json \
  --data outputs/inkling-public/data-20k --output outputs/inkling-public/run-33m \
  --device cuda --precision bf16 --batch-size 16 --accumulation-steps 3 \
  --sequence-length 256 --validation-samples 48 --steps 32 --checkpoint-every 16
```

原实验读取项目的双语归档。若已有包含 `corpus.sqlite` 的归档，在上面的数据准备命令中以 `--corpus-root "$CORPUS" --corpus-scale 4` 替换 `--public-sample`，并将 `CORPUS` 指向归档目录。[语料选择与分组](../../minifrontier/data/miniinkling2.py)

## 用三个外部基准检验训练

| 参数 | 样本和指标 |
|---|---|
| `--suite agreement` 或 `--suite blimp` | BLiMP 按整句对数概率比较英语最小句对。前者用两个一致性范式、2,000 对句子，后者用完整 67 个范式、67,000 对句子。胜率越高越好。 |
| `--suite wikitext` | WikiText-2 raw 英语测试集，报告预测每个 UTF-8 字节的成本（bits/byte），越低越好。运行需要 `data` 依赖。 |
| `--suite sling` | SLING 固定抽样的 2,432 对普通话句子。报告全部句对的正确率和九类语法现象等权的平均正确率。 |

从较小的 BLiMP 子集开始。评测器下载固定版本的外部数据，同时在训练、验证文本中检查样本重叠。结果文件记录模型和分词器的校验值。

```bash
uv run minifrontier inkling2 evaluate --device cpu --suite agreement \
  --checkpoint outputs/inkling-public/run/latest.pt --tokenizer outputs/inkling-public/run/tokenizer.json \
  --data-dir outputs/inkling-public/blimp --output outputs/inkling-public/agreement.json \
  --check-corpus outputs/inkling-public/data/pretrain.train.jsonl \
  --check-corpus outputs/inkling-public/data/pretrain.val.jsonl
```

切换评测集时更换 `--suite`、`--data-dir` 和 `--output`。运行 WikiText-2 时用 `uv run --extra data minifrontier` 启动同一命令，独立 CPU 环境则在该环境安装项目的 `data` extra。若训练种子为 42，可加上 `--initial-seed 42` 并写另一个结果文件，测量同一配置训练前的随机基线。[评测实现](../../minifrontier/evaluation/miniinkling2.py) · [两种中文平均分的解读](../experiments/miniinkling2-chinese.md)

## 用自己的数据比较一圈和三圈

将自己的语料分为独立的训练与验证 JSONL，每行至少包含一个非空 `text` 字段。在准备数据的命令中，用 `--train-jsonl TRAIN --val-jsonl VAL` 替换 `--public-sample`。数据较少时，实际学到的词表可能小于 4,096 项，可在 `data/manifest.json` 查看 `tokenizer.vocab_size` 并同步到模型配置。

以下示例使用前文已准备的 `data` 和教学配置，在两个目录中各训练 40 步。两组共用相同的初始种子、词表、样本顺序与批量，唯一改变的模型配置是 `loop_num_passes`。正式教学对照的预算是每组 2,048 步。

```bash
mkdir -p outputs/inkling-public/loops
python - <<'PY'
import json
from pathlib import Path

base = json.loads(Path("configs/miniinkling2-teaching.json").read_text())
for passes in (1, 3):
    config = dict(base, loop_num_passes=passes)
    path = Path(f"outputs/inkling-public/loops/passes-{passes}.json")
    path.write_text(json.dumps(config))
PY

for passes in 1 3; do
  OMP_NUM_THREADS=2 uv run minifrontier inkling2 train \
    --config "outputs/inkling-public/loops/passes-$passes.json" \
    --data outputs/inkling-public/data --output "outputs/inkling-public/loops/run-$passes" \
    --device cpu --batch-size 2 --sequence-length 128 --seed 42 --steps 40 --checkpoint-every 20
done
```

分别用两个目录里的 `latest.pt` 和 `tokenizer.json` 运行前面的评测命令，并为结果选择不同的文件名。默认评测采用检查点保存的圈数。如果想测量训练后减少计算的代价，另对三圈权重加一次 `--loop-passes 1` 的评测。这样得到的是同一模型改变推理深度的结果。[已完成的配对实验](../experiments/miniinkling2-training.md)
