# 训练与恢复 Kimi、Qwen 和 DeepSeek-V4

`minifrontier train` 读取模型配置和编码数据，每次更新后记录语言建模损失、学习率与有效 token 数。下面用[离线示例](quickstart.md)生成的小配置手动暂停一次训练，再读回优化器和样本游标。MF1 使用独立的 [`mf1 train` 接口](minifrontier1.md)，DeepSeek-V4.1 的联合训练见[视觉课程](v41-vision-curriculum.md)。

## 运行一次可恢复的训练

先运行文本 quickstart，保留 MiniDeepSeek-V4 的输出。随后在仓库根目录使用 Bash 执行以下命令。两次调用共用一套参数，训练总预算均为 8 次更新。

```bash
EXAMPLE=outputs/quickstart-cpu/minideepseekv4
RUN=outputs/deepseek-resume-example
export MINIFRONTIER_MIN_FREE_GIB=1 OMP_NUM_THREADS=2
train=(
  uv run minifrontier train --model minideepseekv4 --stage pretrain
  --config "$EXAMPLE/config.json" --data "$EXAMPLE/data/encoded" --output "$RUN"
  --steps 8 --sequence-length 64 --batch-size 2 --grad-accum 1
  --optimizer adamw --lr 0.001 --warmup-steps 1 --seed 42 --device cpu
  --save-every 2 --eval-every 2 --eval-batches 0 --log-every 1 --no-tensorboard --run-kind acceptance
)
"${train[@]}" --stop-after-updates 4
"${train[@]}" --resume "$RUN/checkpoint.pt"
```

第一次调用在第 4 步提交检查点。第二次调用载入权重、优化器、数据位置和各进程的随机状态，从第 5 次更新开始。完成后，`status.json` 中的 `step` 为 8。恢复同一阶段需沿用原来的模型、数据、词表、预算和进程数。

## 数据与配置

| 输入 | 选择方法 |
|---|---|
| 模型配置 | 缩比研究配置使用 `configs/strategies/{minikimik3,miniqwen4,minideepseekv4}-v2.json`。V4 的视觉迁移用 `minideepseekv4-vision-v1.json`。根目录下的对应配置适用于早期文本实验。 |
| 文本数据 | 从 `prepare-public-data` 的小样本或已有候选开始，用 `prepare-tokenizers` 训练词表，再用 `encode-data` 写出训练分片和清单。[数据与划分](data-sources.md) |
| 图文数据 | 按模型的视觉处理器准备原生媒体编码。一组组件须引用同一文本编码，并使用一致的 tokenizer、媒体配置和样本划分。 |

例如，将自然图像与文字识别组件组合为一个 Kimi 数据入口。训练器从原组件读图，共享的文本只采样一次。

```python
from minifrontier.data.native_components import assemble_native_components

assemble_native_components(
    ["data/kimi-native-natural", "data/kimi-native-ocr"],
    "data/kimi-native-combined",
)
```

## 训练阶段与启动条件

| 模型 | 主预训练课程 | 阶段转换 |
|---|---|---|
| MiniKimi-K3 | K1–K4 合计 2B 主 CE token | 逐步加入图像、视频和较长序列 |
| MiniQwen4 | Q1、Q2 训练 dense 主干，Q3 训练索引器，Q4、Q5 稀疏训练与冷却 | 主 CE 预算为 3B，索引器另按输入 token 计量 |
| MiniDeepSeek-V4 | D1–D5 训练文本主干，D3 学习索引，其余阶段合计 2.5B 主 CE token | 视觉扩展可从文本权重接入视觉塔，再做视觉 warmup 与联合训练 |

普通 `--init` 适合拿上阶段权重开始新的优化。接续正式预训练课程时，`--pretraining-program`、`--pretraining-phase` 和 `--schedule program` 共同定义继承的优化器状态、累计 CE 和学习率。结构或精度变更可选 `--init-transition text-to-vision`、`qat` 或 `mtp-weight`。DeepSeek 的 `--visual-warmup` 阶段分别设置视觉塔和投影学习率。[课程与预算](../pretraining-plan.md) · [阶段配置](../../configs/strategies)

`--run-kind strategy` 从 Git 检出运行，使用 `--strategy-plan`、`--strategy-phase`、`--strategy-evidence` 绑定数据、源码及前驱权重。单机小规模配置可使用 `--run-kind acceptance`。DDP 在每张 GPU 上保留一份完整的模型与优化器，显存规划应按每张卡计算。

## 保存、恢复与评估

| 产物 | 阅读或加载方式 |
|---|---|
| `metrics.jsonl`、`status.json` | 前者记录训练与验证事件，后者记录上次保存的步数、阶段及 token 账本 |
| `run.json` | 查实际配置、数据与词表标识、运行参数和源码版本 |
| `checkpoint.pt` | 同阶段精确恢复时交给 `--resume` |
| `best-model.pt`、`model.pt` | 分别用于读取留出损失最优的权重和本阶段结束时的权重 |
| `performance.json` | 达到采样窗口后给出吞吐与显存统计 |

预训练权重用于续写时选 `--completion`。单张图片适用于含视觉模块、并在图文数据上训练过的权重。下面的 `TEXT_MODEL` 和 `VISION_MODEL` 分别指向这两类文件。

```bash
uv run minifrontier generate --checkpoint "$TEXT_MODEL" \
  --prompt 'Once upon a time' --completion --device cpu
uv run minifrontier generate --checkpoint "$VISION_MODEL" \
  --prompt '图中有什么？' --image "$IMAGE" --mode direct --effort low --device cpu
```

[本地进度与滚动保存](../operations/experiment-management.md) · [后训练数据格式](posttraining-adaptation.md) · [草稿训练](draft-adaptation.md) · [检查点工作台](demo-experiments.md)
