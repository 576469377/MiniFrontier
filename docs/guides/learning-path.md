# 从一条样本追到一次回答

MF1.0 的离线样例里有一道色块题。图片是蓝色，问题是 `Color?`，参考答案是 `blue`。从这道题出发，可以在自己的 CPU 上看到图片占了几个位置、哪些 token 提供了监督，以及训练后的模型实际生成了什么。

## 先得到一个能加载的检查点

已完成首页快速开始的读者可以直接[查看样本和训练标签](#训练时究竟要预测哪些-token)。首次训练时，在[安装好 MiniFrontier](installation.md)的仓库根目录运行离线示例。训练先在第 4 步保存，恢复至第 8 步，再完成 indexer、P2 和指令微调各两步。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MINIFRONTIER_MIN_FREE_GIB=1 \
  uv run minifrontier mf1 quickstart --model-version 1.0 \
    --device cpu --output outputs/mf1-quickstart
```

运行产生三个接下来会用到的文件。训练集的 `data/train.jsonl` 保存原始问答，`model.json` 给出这次训练的结构，`sft/checkpoint.pt` 保存最终权重。三条路径都相对 `outputs/mf1-quickstart/`。[MF1 训练阶段、评估与导出](minifrontier1.md)

## 训练时究竟要预测哪些 token

打开训练样本 `train-32`。16 × 16 像素的图片被编码为四个视觉特征位置。用户的问题占两个文本 token，即 `Color` 和 `?`。下面用训练器的数据集读取这条样本，再调用同一编码器构造生成前缀。[MF1 样本编码](../../minifrontier/data/minifrontier1.py)

```bash
uv run python - <<'PY'
import json
from pathlib import Path

from minifrontier.data.minifrontier1 import RecordDataset, encode_record
from minifrontier.models.minifrontier1 import MiniFrontier1Config

run = Path("outputs/mf1-quickstart")
config = MiniFrontier1Config(**json.loads((run / "model.json").read_text()))
dataset = RecordDataset(run / "data", "train", config)
index = next(i for i in range(len(dataset)) if dataset.record(i)["sample_id"] == "train-32")
record = dataset.record(index)
example = dataset[index]
prompt = encode_record(record, dataset.tokenizer, config, dataset.media_root, generation_prompt=True)

ids = example["input_ids"][0].tolist()
labels = example["labels"][0].tolist()
prefix = prompt["input_ids"][0].tolist()
print("参考答案", record["expected"])
print("生成前缀", len(prefix), prefix == ids[:len(prefix)])
print("监督目标", [dataset.tokenizer.id_to_token(t) for t in labels if t != -100])
PY
```

此配置输出 `参考答案 blue`、`生成前缀 13 True`、`监督目标 ['<|final|>', 'blue', '<|eos|>']`。完整样本共 15 个位置。图片和问题给模型提供上下文，它们的标签均为 `-100`，训练损失会跳过这些位置。有效标签按下一 token 对齐，例如读到 `<|final|>` 后，模型要预测 `blue`，再预测结束符。

## 让模型自己回答

这次给模型相同的图片和问题，只提供上面核对过的 13 个前缀位置。生成从 `<|final|>` 之后开始，温度设为零，每步选择概率最高的 token。

```bash
uv run minifrontier mf1 generate --device cpu \
  --checkpoint outputs/mf1-quickstart/sft/checkpoint.pt \
  --prompt 'Color?' --image outputs/mf1-quickstart/data/media/train-32-0.png \
  --temperature 0 --max-new-tokens 12
```

在这次 CPU 运行中，`vision_tokens` 为 4，`generated_tokens` 为 1，`termination` 为 `eos`，`text` 为空字符串。模型第一步就选择了结束符。这张蓝图是训练样本，输出能帮助检查编码和生成是否接通。判断模型是否学会看图，还需要在留出图片上比较回答。[MF1 生成实现](../../minifrontier/inference/minifrontier1.py)

## 看图时模型用了什么

怎样区分模型认出了颜色，还是恰好常答「红色」？下面是另一次实验，使用 MiniDeepSeek-V4.1 和两张从未参与训练的图。保持问题、权重和解码设置相同，只改变图片。

![同一个颜色问题，左图是黄圆，右图是红圆，第 8,665 步的 V4.1 对两图均回答红色。](../assets/v41-image-swap-example.png)

**图 1　同题换图。** 第 8,665 步的模型在左图答错、在右图答对。只看右图的一次正确回答，无法判断它是否使用了颜色信息。

把这个操作推广到 180 道中英文短答，颜色、数量和位置各 60 道。每道题先配原图，再换成问题相同、答案不同的另一张图。**两次都按原图答案计分**。如果模型依赖图片，换图后一般会少得分。

由第 8,250 步出发训练至第 8,665 步的两个分支分别使用旧数据和加入可核验短答、逐行 OCR 的新数据。训练窗口约有 736 万个监督 token，图像曝光次数分别为 4,415 与 4,416。旧分支在原图和换图上均答对 0/180，新分支答对 14/180 和 18/180。新增数据提高了原图准确率，但同一权重在换图后又多答对四道。

随后，从旧分支的第 14,034 步权重出发，换用聊天模板，对 4,480 条图文训练题及 256 条文本对话做指令微调。624 次更新，每批 8 条，共处理 4,992 条样本。相同的 180 道短答在微调后得到以下结果。

| 任务 | 原图，按原答案计分 | 换图，按原答案计分 |
|---|---:|---:|
| 颜色 | 19/60 | 16/60 |
| 数量 | 17/60 | 12/60 |
| 位置 | 10/60 | 9/60 |
| 合计 | 46/180 | 37/180 |

原图优势为 9 道，即 **5.0 个百分点**。按任务和语言分层，以配对图片为单位重采样 10,000 次，95% 区间为 0.0 至 10.6 个百分点。在另外 80 道逐行 OCR 上，两种条件都产生了 926 次字符编辑，参考答案合计 964 个字符，均无整行完全正确。字符错误率将插入、删除、替换的最少总次数除以参考字符数，因此能反映多写和漏写。[图文数据和训练配方](v41-vision-curriculum.md) · [固定版本的完整对照条件](https://github.com/576469377/MiniFrontier/blob/4984962dd076131f983842548bef115ea2069d9b/docs/guides/learning-path.md#看图时模型用了什么)

在更简单的四色实验中，问题始终相同，四种颜色各占四分之一。两次不同种子的训练都在 96 张留出图上答对 96 道。换成另一种颜色后，按**新图颜色**计分，两次也都是 96/96。训练时始终用统一灰图，两次都只答对 24/96。这个对照测出了模型对颜色的依赖，适用范围是该生成器的四色图形。[生成这些题](../../scripts/prepare_v41_learning.py) · [复查换图评分](../../scripts/evaluate_v41_learning.py)

## 用文本底座训练双语助手

图片实验把获取视觉特征和答对问题分别测量。文本实验也可以分别测量**模型何时结束回答**和**回答是否正确**。下面使用 MiniDeepSeek-V4.1 的第 11,946 步文本权重，以贪心方式生成，最多 48 个 token。固定 20 个中英文提示，其中 16 个有可严格匹配的短答。

| V4.1 权重 | 通用提示，短答完全匹配 | 通用提示，限长内主动结束 |
|---|---:|---:|
| 文本父权重 | 0/16 | 0/20 |
| 普通对话微调后 | 0/16 | 6/20 |
| 再加入核验过的双语短答后 | 2/16 | 19/20 |

第一轮用普通对话做了 1,709 次 AdamW 更新，每批 8 条。第二轮加入 2,390 条含可核验答案的数据，包括中英文材料抽取和可计算的指令。按参与损失的 token 计，短答与自然对话之比为 3∶1。319 次更新共训练了 13,175 个监督 token。在独立的 48 道短答上，两轮微调后的主动结束数从 6 升到 47，完整答对数从 0 升到 3。训练调整对输出长度的影响远大于对这组新题准确率的影响。[对话数据准备](../../scripts/prepare_chat_sft.py) · [完整设置、独立题源及 MiniMind 对照](https://github.com/576469377/MiniFrontier/blob/4984962dd076131f983842548bef115ea2069d9b/docs/guides/learning-path.md#用文本底座训练双语助手)
