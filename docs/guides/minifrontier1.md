# MF1.0 与 MF1.1 的训练、评估和导出

两个版本都用 `minifrontier mf1` 处理图文数据、训练和生成。MF1.0 的残差主干采用四路 GR，并支持多 token 预测和草稿训练。MF1.1 改用 Single-Pass mHC，使用独立的模型配置与权重。选择版本后，让它的模型配置、数据视图、分词器和检查点配套使用。[MF1.0 架构](../models/minifrontier1.md) · [MF1.1 架构](../models/minifrontier11.md)

## 离线最小示例

在[安装好 MiniFrontier](installation.md)的仓库根目录执行以下命令。训练集有 32 条算术、32 条色块图像和 8 条视频记录，另有独立留出分组。示例用四层模型在本机完成一次训练。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MINIFRONTIER_MIN_FREE_GIB=1 \
  uv run minifrontier mf1 quickstart --model-version 1.0 \
    --device cpu --output outputs/mf1-quickstart
uv run minifrontier mf1 generate \
  --checkpoint outputs/mf1-quickstart/sft/checkpoint.pt \
  --prompt 'Color?' --image outputs/mf1-quickstart/data/media/train-32-0.png \
  --max-new-tokens 12 --temperature 0 --device cpu
```

训练先在 pilot 第 4 步保存，再恢复到第 8 步。随后 indexer、P2、SFT 各训练两步。`report.json` 列出各阶段结果。生成命令读取的是训练集图片，返回的 `vision_tokens` 可以用来核对图像是否进入模型。运行 MF1.1 时使用 `--model-version 1.1` 并换一个输出目录。

在留出样本上测量时，指定阶段检查点和该运行的数据目录。`--generation` 会在损失以外执行生成任务，报告包含汇总和逐样本结果。

```bash
uv run minifrontier mf1 evaluate \
  --checkpoint outputs/mf1-quickstart/sft/checkpoint.pt \
  --data outputs/mf1-quickstart/data --split val --generation \
  --output outputs/mf1-evaluation.json --device cpu
```

## 准备自己的数据

每行 JSONL 是一个样本。下面的字段共同决定样本来自哪里、怎样划分、哪些位置参与损失。[样本格式与校验](../../minifrontier/data/minifrontier1.py)

| 字段 | 内容 |
|---|---|
| `sample_id`、`split_group`、`language`、`domain` | 样本标识、相关样本组、语言和训练域 |
| `source`、`provenance.license_record` | 来源的数据集、固定版本、记录 ID 和许可记录 |
| `messages`、`supervision.type` | 带角色和类型的消息，损失类型为 `answer_ce` 或 `continuation_ce` |
| `media` | 图片或视频的 ID、相对路径、尺寸和哈希。消息中的 `media_id` 与资源一一对应，视频另外记录每帧哈希与递增时间戳。 |

把准备好的 `records.jsonl` 放在 `data/candidate/`。同目录的 `allowed-sources.json` 是 JSON 数组，每项包含 `dataset`、`revision`、`license_record` 和 `"status": "admitted"`。以下示例按 MF1.0 的研究配置生成 32K 词表和紧凑编码。

```bash
uv run minifrontier mf1 prepare-data --input data/candidate/records.jsonl \
  --source-allowlist data/candidate/allowed-sources.json --output data/mf1-candidate --max-gib 8
uv run minifrontier mf1 tokenizer --data data/mf1-candidate --vocab-size 32768
uv run minifrontier mf1 encode --data data/mf1-candidate \
  --config configs/minifrontier1/model_228m_native.json \
  --output data/mf1-encoded --compact --max-gib 16
```

准备器将相关文本和媒体分在同一组，分词器只在训练集拟合。紧凑格式保存 16 位 token ID、监督位图和稀疏媒体索引。训练时按样本重建位置和边界，从原始图像或视频帧计算视觉特征。更换词表后需要重新编码。文档页可设 `"representation": "document"`，同一图像的缩略图和局部裁剪共享视觉 token 预算。[数据来源与划分](data-sources.md#已做的处理)

<details>
<summary>跨机器读取原始图片</summary>

在数据主机上将图片目录绑定至本机端口。在训练机另开一个终端，使用 SSH 转发到该端口。

```bash
# 数据主机
python -m http.server 18390 --bind 127.0.0.1 --directory /path/to/corpus/images
# 训练主机
ssh -NT -L 127.0.0.1:18390:127.0.0.1:18390 user@data-host
```

下面假定三个紧凑组件已经写到训练机，第三个组件的媒体引用以 `images/` 开头。每次读取都按内容哈希核对图片，缓存保存原始字节。例中最多使用 6 GiB 缓存，并为所在文件系统保留 80 GiB。长跑前应按自己的磁盘和留出图片总量设置这两个值。

```python
import json
from pathlib import Path
from minifrontier.data.minifrontier1_components import assemble_components
from minifrontier.models.minifrontier1 import MiniFrontier1Config

config = MiniFrontier1Config(
    **json.loads(Path("configs/minifrontier1/model_228m_native.json").read_text())
)
components = ["data/mf1-text", "data/mf1-natural", "data/mf1-documents"]
assemble_components(
    components,
    "data/mf1-combined",
    config,
    media_access={
        components[2]: {
            "base_url": "http://127.0.0.1:18390/",
            "uri_prefix": "images/",
            "cache_dir": "../media-cache-documents",
            "max_bytes": 6 * 1024**3,
            "max_file_bytes": 64 * 1024**2,
            "reserve_bytes": 80 * 1024**3,
        }
    },
)
```

</details>

## 阶段与恢复

以下实验复用前面 quickstart 的数据与配置，在新的输出目录训练 20 步。第一条训练命令在第 10 步暂停，第二条使用同一总预算接续。Bash 数组用来保持两次调用的参数一致。

```bash
export MINIFRONTIER_MIN_FREE_GIB=1 OMP_NUM_THREADS=2
train=(
  uv run minifrontier mf1 train --phase pilot
  --config outputs/mf1-quickstart/model.json --data outputs/mf1-quickstart/data
  --output outputs/mf1-local-pilot --device cpu --steps 20 --input-batch-tokens 64
)
"${train[@]}" --stop-after-updates 10
"${train[@]}" --resume outputs/mf1-local-pilot/checkpoint.pt
```

用 `uv run minifrontier mf1 params --model-version 1.0` 查看参数量，用 `uv run minifrontier mf1 recipe --model-version 1.0` 查看阶段预算。基础课程按 P0、P1、indexer、P2、P3 推进，其中 P0–P3 合计 3B 主 CE token，indexer 单独计算输入 token。跨阶段按配方继承优化状态。联合训练分别统计语言交叉熵、MTP 和索引器损失所用的位置。

默认每次更新目标为 16,384 个输入 token，`--batch-size 8` 控制微批最多有多少行。评估显存时需要按实际长度和媒体分布测量。正式运行加 `--run-kind strategy --token-budget <预算> --evidence <证据文件>`，从与数据和前驱权重相匹配的 Git 源码启动。[阶段配置](../../configs/minifrontier1) · [训练进度与磁盘](../operations/experiment-management.md)

## 后训练与草稿

以下两个 CPU 示例均从 MF1.0 的 SFT 权重开始。RL 使用带验证器的任务，草稿阶段冻结目标模型，用候选 token 学习多个未来位置。

```bash
export MINIFRONTIER_MIN_FREE_GIB=1 OMP_NUM_THREADS=2
uv run minifrontier mf1 posttrain --phase rl \
  --checkpoint outputs/mf1-quickstart/sft/checkpoint.pt --data outputs/mf1-quickstart/data \
  --output outputs/mf1-rl-check --steps 2 --max-tokens 4 --device cpu
uv run minifrontier mf1 posttrain --phase draft \
  --checkpoint outputs/mf1-quickstart/sft/checkpoint.pt --data outputs/mf1-quickstart/data \
  --output outputs/mf1-draft-check --steps 2 --max-tokens 2 --device cpu
```

RL 在同一问题的多份回答间计算相对奖励。所有回答得到相同奖励时会跳过这次更新。`rollouts.jsonl` 记录采样对数概率和奖励。正式 RL/teacher 配方按生成的 token 设预算，默认每次取 32 个 prompt、每题 4 个回答。工具返回的观察参与下轮输入，掩码将它们排除在回答损失外。

`posttrain` 也支持 teacher、OPD 和 DPO。`train-teachers` 可从基础权重构建候选教师，`qualify-teacher` 按领域槽位比较教师与基础模型在留出集上的表现。OPD 在学生前缀上让教师读取相同媒体，计算词表分布的 KL 散度。MF1.0 的草稿绑定确切的目标权重，生成时加入 `--draft-checkpoint <文件> --draft-steps 4`。MF1.1 关闭 MTP，草稿适配仅适用于 1.0。

## 导出和诊断 Demo

```bash
uv run minifrontier mf1 export \
  --checkpoint outputs/mf1-quickstart/sft/checkpoint.pt --output outputs/mf1-export
uv run minifrontier mf1 demo --checkpoint outputs/mf1-export/model.pt \
  --device cpu --port 7861 --allow-unqualified
```

打开 `http://127.0.0.1:7861`，给模型一张图或一段视频，先预览实际送入的尺寸、帧和视觉 token，再生成回答。`--allow-unqualified` 用于本地试验尚未通过能力评估的检查点。[工作台操作](demo-experiments.md#mf1-图片与视频)

默认导出 FP32 推理权重，`--dtype bfloat16` 可转换精度。`--int8 --group-size 64` 将专家与共享专家的线性权重按组存为 INT8，在 CPU 参考路径反量化后计算。CUDA 的分组专家执行路径需要浮点格式。比较精度时应对导出的文件重新评估。
