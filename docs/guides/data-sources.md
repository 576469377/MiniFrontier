# 训练数据、划分和监督目标

同一篇文章在不同词表下会产生不同数量的 token。同一段对话也可以学续写全文，或只学助手的回答。复做一次实验需要同时确定**语料版本、数据划分、分词器和监督位置**。本仓库分发读取器和配置，公开数据按需在本机获取。

## 为实验选择数据

| 实验 | 训练与留出数据 | 本地入口 |
|---|---|---|
| 在 CPU 上学习训练流程 | 文本示例生成 112 道加法题。MF1 另外生成色块图像和短视频，训练和验证按组划分。 | [文本示例](quickstart.md) · [MF1 图文示例](minifrontier1.md#离线最小示例) |
| MiniInkling-2 的一圈、三圈对照 | 159 万参数版的训练集用英文 3,000 篇、中文 1,000 篇，验证集另取英文 120 篇、中文 40 篇，训练集拟合 4,096 项 BPE。33.03M 配置另用 16,000 篇文档与 20,000 项词表。 | [使用自己的文本训练](miniinkling2.md) · [语料规模与实测结果](../experiments/miniinkling2-training.md) |
| 来源模型和 MF1 的预训练 | 冻结的中英教育文本、数学、代码、对话，按各自课程加入图片和视频。 | [来源模型训练](training.md) · [MF1 训练](minifrontier1.md) |
| V4.1 双语对话微调 | 从固定版 MiniMind 的 905,718 行里选出完整中英对话，训练/验证/测试为 13,666 / 132 / 134 条。训练集有 14,723 个助手回答和 1,792,925 个监督 token。 | [语料版本](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/312afb4f76391145c6902f765bb51691c09a12f5) · [准备与训练命令](#训练-v41-双语助手) |

## 公开来源

下表链接指向读取器固定的上游版本。条款摘自来源记录，数据集、底层内容和代码各自保留其许可。

| 来源 | 读入什么 | 来源记录 |
|---|---|---|
| [Fineweb-Edu-Chinese-V2.1](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/tree/a5b574efa48beb3a8f6887ef0b093becf004328b) | `4_5` 的中文教育文本 | 数据卡标注 Apache-2.0，保留子来源 |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) | `sample/10BT` 的英文教育文本 | ODC-BY，保留原网页权利 |
| [OpenWebMath](https://huggingface.co/datasets/open-web-math/open-web-math/tree/fde8ef8de2300f5e778f56261843dab89f230815) | 数学网页 | ODC-BY、Common Crawl 条款及原网页权利 |
| [CodeParrot train](https://huggingface.co/datasets/codeparrot/codeparrot-clean-train/tree/3e6ab65f2864931e041f6a82db9b5a6ec2b71ab4) | 按许可和语法筛选的 Python 代码 | 逐文件筛选 Apache-2.0、MIT、BSD 声明，部分原仓库 commit 缺失 |
| [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a) | `train_sft` 中的多轮英文对话 | 数据卡标注 MIT |
| [ALLaVA-4V](https://huggingface.co/datasets/FreedomIntelligence/ALLaVA-4V/tree/0fd42fce5c047d387a4bb5318d588eae9a9797f0) | 自然图像描述与问答 | CC-BY-NC-4.0，保留底层图片权利 |
| [CoSyn-400K](https://huggingface.co/datasets/allenai/CoSyn-400K/tree/86e46e1fd5e754d056169f0fb38f06c6997ff7de) | 文档、图表和视觉问答 | ODC-BY、生成内容条款及 Ai2 使用说明 |
| [PE-Video](https://huggingface.co/datasets/facebook/PE-Video/tree/43a297dde47e2036721f259397df04b3c338d002) | 时长 2–30 秒的真实片段，读入完整英文人工描述与 8 帧图像 | CC-BY-NC-4.0，保留原视频权利 |
| [Docmatix](https://huggingface.co/datasets/HuggingFaceM4/Docmatix/tree/0725b65616e0e5f6024be10e38ddf8d8c48664fd) | 原记录恰有两页、且预算允许保留完整问答的 PDF。答案由上游模型生成。 | 数据卡标注 MIT，保留原 PDF 内容权利 |

ALLaVA 与 CoSyn 的图像按固定版 FineVision 读取，合成 OCR 另记录文本与渲染资源。视频和双页文档属于后续增量，是否已被某次训练使用，以该运行绑定的组件清单为准。[FineVision 版本](https://huggingface.co/datasets/HuggingFaceM4/FineVision/tree/3c380a731a3429c1d04693d6ec16d7e683def84c) · [图像读取器](../../minifrontier/data/visual_sources.py) · [视频读取器](../../minifrontier/data/video_sources.py) · [双页读取器](../../minifrontier/data/multipage_sources.py)

## 冻结语料有多大

| 文本语料 | 训练文档 | 64K 词表的监督 token | MF1 32K 词表的监督 token |
|---|---:|---:|---:|
| 2026-09-11 首阶段 | 396,842 | 约 533M | 约 570M |
| 2026-09-12 扩展版 | 484,918 | 约 676.9M | 约 723.3M |

首阶段另有 3,737 篇验证文档和 4,432 篇测试文档。扩展版保持已有留出组，MiniDeepSeek-V4 的 D2 用到该版本。两列 CE 是同一批文档的不同编码。重复采样会增加训练消费量，独立文档数保持不变。V4.1 的文本线复用 64K 编码，MF1.1 通过绑定自身配置的数据视图复用 MF1 的文本和像素。[阶段预算与数据供给](../pretraining-plan.md#data)

## 已做的处理

1. 固定来源版本、读取位置、种子和原文标识。文本检查长度、编码和字段，代码另外检查逐文件许可和 Python 3 语法。
2. 对文本做精确、近似去重，把同源文档、同图问答和 OCR 派生记录放进同一组，再划分训练、验证和测试。对 HumanEval、MBPP、GSM8K 与登记的视觉评测做重叠检查，排除命中的 TextVQA 图片组。
3. 只在训练集拟合分词器。编码时记录词表哈希、处理器和分领域 CE 数量。图像模型从原始像素提取特征，媒体占位、padding 与辅助 MTP 均从主 CE 分母中剔除。
4. 绑定训练输入时核对组件、样本边界、监督掩码及固定留出库存。当前质量记录以机械筛选为主，逐来源人工复核的覆盖范围见各组件清单。[文本读取器](../../minifrontier/data/public_sources.py) · [数学与合并](../../minifrontier/data/pretraining.py) · [代码筛选](../../minifrontier/data/code_sources.py)

## 在本地合并候选数据

先准备采用同一参考 tokenizer 的文本和代码候选目录。以下命令取得固定评测集，再合并两个候选。合并会保留原有留出组，若同源组相连则 test 优先于 val。输出到新目录后，再绑定正式词表和阶段编码。

```bash
uv sync --locked --extra data
uv run python -m minifrontier.data.evaluation --output data/base-evaluation-v1
uv run python -m minifrontier.data.pretraining merge \
  --inputs data/text-candidate-v1 data/code-candidate-v1 \
  --evaluation data/base-evaluation-v1 --output data/base-candidate-v1 \
  --max-gib 12
```

## 训练 V4.1 双语助手

准备表中固定版本的 MiniMind 文件 `sft_t2t_mini.jsonl`，将 `SFT_JSONL` 设为它的本机路径，`PARENT_DIR` 设为含 V4.1 文本父权重 `model.pt` 和 `tokenizer.json` 的目录。以下命令编译对话，在 `chat-audit.json` 中给出完整回答数和监督 token。默认上下文为 384，已有评测题可用 `--exclude-prompts` 传入问题字符串的 JSON 数组。

```bash
uv run python -m scripts.prepare_chat_sft \
  --source "$SFT_JSONL" --revision 312afb4f76391145c6902f765bb51691c09a12f5 \
  --tokenizer "$PARENT_DIR/tokenizer.json" --output outputs/chat-data
```

训练步数取能覆盖一遍训练集的最小整数，每步 8 个样本，最后一批从下一遍开头补齐。脚本输出的固定语料有 13,666 条训练样本，对应 1,709 次更新。

```bash
updates=$(uv run python - <<'PYCODE'
import json
from pathlib import Path

audit = json.loads(Path("outputs/chat-data/chat-audit.json").read_text())
print((audit["splits"]["train"]["examples"] + 7) // 8)
PYCODE
)
uv run --extra training minifrontier train --device cuda --model minideepseekv41 --stage sft \
  --init "$PARENT_DIR/model.pt" --data outputs/chat-data/encoded \
  --output outputs/chat-sft --steps "$updates" --sequence-length 384 \
  --batch-size 8 --grad-accum 1 --optimizer adamw --lr 0.00005 \
  --weight-decay 0.01 --warmup-steps 51 --seed 20261109 --no-tensorboard
```

用相同的提示和解码条件评估父权重和微调后的权重。可以分别记录短答完全匹配数和主动结束数，检查哪些改变能归因于答案格式，哪些提高了内容准确率。[留出集测量与短答实验](learning-path.md#用文本底座训练双语助手)

## 从原始 UltraChat 恢复多轮对话

恢复回合边界后，模型可以只对助手回答计损失，并在完整会话长度超过上下文时按整条筛除。转换器按原 Parquet 行组、行号、prompt ID 和内容哈希找回冻结语料中的 32,953 条会话。它们含 104,086 个助手回合，训练、验证、测试分别有 32,305、308、340 条。[固定版 UltraChat 分片](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/blob/8049631c405ae6576f93f445c6b8166f76f5505a/data/train_sft-00002-of-00003-ee46ed25cfae92c6.parquet)

在仓库根目录使用以下命令。`DATA` 指向旧训练数据的根目录，`UPSTREAM` 指向含固定分片的目录，`OUT` 是新产物的父目录。第一步还原会话并编码，第二步替换旧库中的对应样本，逐段核对其余 463,819 个样本的 token 和标签。

```bash
uv run python -m scripts.rebuild_ultrachat \
  --corpus "$DATA/pretraining-canonical-text-v2" \
  --previous "$DATA/pretraining-text-64k-v5" \
  --parquet "$UPSTREAM/train_sft-00002-of-00003-ee46ed25cfae92c6.parquet" \
  --output "$OUT/ultrachat-dialogue"

uv run python -m scripts.merge_ultrachat \
  --previous "$DATA/pretraining-text-64k-v5" \
  --restored "$OUT/ultrachat-dialogue/encoded" \
  --output "$OUT/pretraining-text-64k-aligned"
```

用 MF1 的 32K 词表编译同一批对话时，应同时提供对应的模型配置。64K 编码对助手正文和 EOS 计算损失，合计 31,288,602 个监督 token。MF1 还监督助手角色后的 final 标记，总数为 33,169,964。

```bash
uv run python - "$OUT/ultrachat-dialogue/corpus" "$DATA/pretraining-mf1-text-v4/tokenizer.json" "$OUT/mf1-ultrachat" <<'PYCODE'
import json
import sys
from pathlib import Path
from minifrontier.data.minifrontier1_encoding import encode_canonical_text
from minifrontier.models.factory import mf_config

config = mf_config(json.loads(Path("configs/minifrontier1/model_228m_native.json").read_text()))
encode_canonical_text(sys.argv[1], sys.argv[2], sys.argv[3], config)
PYCODE
```

同一批文档在较短上下文中可用的会话大幅减少。表中每格依次列出训练、验证、测试的完整会话数。长度 384 时仅能使用约 3%–4% 的训练会话。

| 上下文长度 | 64K 词表 | MF1 32K 词表 |
|---:|---:|---:|
| 384 | 1,189 / 13 / 16 | 944 / 11 / 11 |
| 512 | 2,742 / 34 / 34 | 2,310 / 31 / 26 |
| 1,024 | 13,771 / 146 / 159 | 12,380 / 131 / 143 |
| 2,048 | 29,482 / 274 / 318 | 28,723 / 265 / 301 |
| 4,096 | 32,292 / 308 / 340 | 32,267 / 308 / 340 |
| 8,192 | 32,305 / 308 / 340 | 32,305 / 308 / 340 |

`rebuild-audit.json` 列出各档实际准入与扣除的监督量，合并目录中的 `corpus-manifest.json` 保存每个划分的数量和校验值。普通网页、数学和代码文档继续使用各自的续写窗口。

<details>
<summary>早期实验用过哪些语料</summary>

MF1.0 的机制实验使用中英文教育文本和生成媒体的小切片，每组 500K CE。早期 Kimi/Qwen 图文诊断只使用 96 张 ALLaVA 图。MiniMind 的早期文本、SFT 和偏好实验使用固定版本的数据，条款按文件分别记录。Python-Edu 配方因缺逐仓库许可，只保留实验记录。[MF1 采样清单](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/archive/experiments/mf1-gpu-mechanism-v1/data-manifest.json) · [早期语言训练复盘](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/archive/legacy/training-failure-v1.md) · [Python-Edu 来源](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/blob/3ba9d605774198c5868892d7a8deda78031a781f/README.md)

</details>
