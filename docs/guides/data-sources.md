# 数据来源与处理

本页记录正式预训练、历史实验与离线示例实际使用的数据。语料来自公开数据集或本项目生成，不使用旗舰模型的官方训练集；数据、tokenizer 和权重的许可独立于代码许可证。

## 首阶段正式预训练

原四模型于 2026-09-11 启动的首阶段共用冻结文本划分。来源模型使用 64K 词表，MF1.0 使用 32K；视觉模型另行绑定图像组件。以下库存对应该次数据版本，各阶段的后续供给见[预训练计划](../pretraining-plan.md#data)。

首阶段冻结文本包含 **396,842 篇训练文档、3,737 篇验证文档、4,432 篇测试文档**。训练划分在 64K 词表下约为 **5.33 亿 CE token**，在 MF1 词表下约为 **5.70 亿**；两者是同一语料的不同编码库存，不能相加或视为训练进度。重复采样会消耗训练预算，但不会增加独立样本数。

| 来源 | 用途 | 本地来源记录中的条款与限制 |
|---|---|---|
| [Fineweb-Edu-Chinese-V2.1](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1) | 中文教育文本，`4_5` 子集 | 数据卡标注 Apache-2.0；保留原始子来源 |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 英文教育文本，`sample/10BT` | ODC-BY；原网页内容的权利单独保留 |
| [OpenWebMath](https://huggingface.co/datasets/open-web-math/open-web-math) | 数学网页文本 | ODC-BY、Common Crawl 条款及原网页权利；领域名不表示逐题正确性已核验 |
| [CodeParrot train](https://huggingface.co/datasets/codeparrot/codeparrot-clean-train) | Python 代码 | 逐文件筛选 Apache-2.0、MIT、BSD 声明；部分原仓库 commit 信息缺失 |
| [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | 对话文本，`train_sft` 分片 | 数据卡标注 MIT |
| [ALLaVA-4V](https://huggingface.co/datasets/FreedomIntelligence/ALLaVA-4V)，通过 FineVision 固定版本读取 | 自然图像描述与问答 | CC-BY-NC-4.0，并保留底层图片权利；后续权重发布需考虑非商业限制 |
| [CoSyn-400K](https://huggingface.co/datasets/allenai/CoSyn-400K)，通过 FineVision 固定版本读取 | 文档与图表 | ODC-BY、生成内容条款及 Ai2 使用说明分别记录 |
| 本项目生成的 OCR | 图中文字识别 | 生成过程、文本来源与渲染资源随组件记录 |

读取与筛选规则见[文本](../../minifrontier/data/public_sources.py)、[数学与合并](../../minifrontier/data/pretraining.py)、[代码](../../minifrontier/data/code_sources.py)和[视觉](../../minifrontier/data/visual_sources.py)实现；组件构造记录见[执行档案](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/archive/experiments/2026-09-10-pretraining-cutover/execution.md)。

## 新增模型的数据复用

2026-09-14 新增的 [MiniDeepSeek-V4.1](../models/minideepseekv41.md) 与 [MF1.1](../models/minifrontier11.md) 复用已有数据来源、划分、tokenizer 和评测排除规则。V4.1 首阶段使用 64K 词表训练文本，视觉暖身和联合训练另列；MF1.1 使用原 MF1 的 32K 词表与媒体编码，从 P0 开始联合训练。

MF1.1 通过绑定新模型配置的数据视图读取原 token、像素和元数据，并校验原文件身份。两个新版本分别记录训练消费量；复用或重复采样不计为新增独立语料。具体配置、数据绑定与阶段比例见[联合方案](../training-strategies/2026-09-14/07-v41-mf11-implementation-and-training.md#数据与复现)。

## 后续阶段增量

2026-09-12 合并后的文本有 484,918 篇训练文档，64K/MF1 词表分别编码为约 676.9M/723.3M CE；MiniDeepSeek-V4 的 D2 已使用该版本。旧验证与测试记录保留，新增来源按组去重后纳入后续阶段。

| 来源 | 数据与当前状态 | 来源条款 |
|---|---|---|
| [PE-Video 训练集](https://huggingface.co/datasets/facebook/PE-Video/tree/43a297dde47e2036721f259397df04b3c338d002) | 完整英文人工描述、2–30 秒原片段和 8 帧真实图像；首批已编码，增量生产中 | CC-BY-NC-4.0，保留原视频权利 |
| [Docmatix](https://huggingface.co/datasets/HuggingFaceM4/Docmatix/tree/0725b65616e0e5f6024be10e38ddf8d8c48664fd) | 完整双页文档与一条原始 QA；首批生产中，按原 PDF 与图像身份分组 | 数据卡标注 MIT，保留原 PDF 内容权利 |

Docmatix 的问答由上游模型生成，不标为人工标注。当前读取器只接受原记录恰好有两页、完整问答符合长度预算的样本；不丢弃页面或截短答案。该任务记录为多页问答，网页段落交错另行准备。[视频](../../minifrontier/data/video_sources.py)和[双页](../../minifrontier/data/multipage_sources.py)读取器均限制来源读取与本地产物规模；候选完成后再绑定各模型编码与训练输入。

## 已做的处理

1. **固定来源。** 记录数据集版本、原始项目或网页、采样种子、读取位置和内容校验值，限制下载与本地存储规模。
2. **格式与质量筛选。** 检查文本长度、编码、字段和来源评分；代码单独检查许可列、文件头声明和 Python 3 语法，不执行源码，也不做破坏缩进的文本归一化。
3. **去重与分组。** 文本进行精确和近重复检查；同源文档、同图问答及 OCR 派生记录按关联组管理，避免跨训练／验证／测试泄漏。
4. **评测排除。** 对固定版本的 HumanEval、MBPP、GSM8K 和已登记视觉评测内容执行重叠检查；发现与 TextVQA 评测图片重合的训练组后已排除。匹配规则不保证发现所有改写、翻译或语义等价内容。
5. **冻结与编码。** tokenizer 仅用训练划分构建，编码记录其 SHA256、处理器配置及各领域 CE 计数。视觉模型消费原始像素，视觉编码器参与训练，不用离线视觉特征代替。
6. **校验训练入口。** 检查组件 hash、监督掩码、样本边界和固定验证库存。每个模型按自己的监督规则计数，媒体占位、padding 和辅助 MTP 不计入主 CE 预算。

**系统性的逐来源人工质量复核尚未完成。** 首阶段按主计划记录的条件开展研究训练，机械检查不替代人工复核，也不构成数据或权重的发布验收。后续变更及已知限制保存在各组件清单中。

## 双语对话微调

11 月的 V4.1 文本微调使用 [MiniMind 语料的固定版本](https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/312afb4f76391145c6902f765bb51691c09a12f5)。从 `sft_t2t_mini.jsonl` 的 905,718 行选择完整的中英文单轮和多轮对话，按问题排除已有评测面板并跨划分去重。最终为训练 13,666、验证 132、测试 134 条。训练集有 14,723 个助手答案、1,792,925 个受监督 token。语言按用户文本中的汉字与拉丁字母估计。

新数据将角色、回答和每轮结束符分别编码。用户问题、图像占位和填充都从对话损失中排除。普通文档继续预测下一个文本 token。学习路线给出[生成语料和开始训练的命令](learning-path.md#用文本底座训练双语助手)。

## 固定版本

读取器固定以下版本；上游更新不会改变已有实验。每次构造的 manifest 另行记录实际样本库存。

| 来源 | 版本 |
|---|---|
| Fineweb-Edu-Chinese-V2.1 | `a5b574efa48beb3a8f6887ef0b093becf004328b` |
| FineWeb-Edu | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` |
| OpenWebMath | `fde8ef8de2300f5e778f56261843dab89f230815` |
| CodeParrot train | `3e6ab65f2864931e041f6a82db9b5a6ec2b71ab4` |
| UltraChat 200k | `8049631c405ae6576f93f445c6b8166f76f5505a` |
| FineVision | `3c380a731a3429c1d04693d6ec16d7e683def84c` |
| ALLaVA-4V 来源 | `0fd42fce5c047d387a4bb5318d588eae9a9797f0` |
| CoSyn-400K 来源 | `86e46e1fd5e754d056169f0fb38f06c6997ff7de` |
| PE-Video | `43a297dde47e2036721f259397df04b3c338d002` |
| Docmatix | `0725b65616e0e5f6024be10e38ddf8d8c48664fd` |

文本与 tokenizer 校验值见[训练执行记录](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/archive/audits/training-infrastructure.json)。

## 历史实验与离线示例

| 数据 | 用途与记录 |
|---|---|
| 本项目生成的算术、色块图像和视频帧 | 离线示例验证训练、恢复和媒体输入；MF1 默认生成 32 条算术、32 条图像和 8 条视频训练记录。[MF1.0 小配置学习实验](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/archive/experiments/mf1-reference-v2/README.md)单独记录其留出结果。 |
| 中英文教育文本与生成媒体的小切片 | MF1.0 两组各 500K CE 的 228M 机制实验；[manifest](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/archive/experiments/mf1-gpu-mechanism-v1/data-manifest.json)保存抽样与划分。后续基础问答诊断见[语言实验档案](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/archive/experiments/mf1-language-performance-v1/README.md)。 |
| [MiniMind 数据集](https://huggingface.co/datasets/jingyaogong/minimind_dataset)，`312afb4f76391145c6902f765bb51691c09a12f5` | 早期文本预训练、SFT 和偏好训练，结果见[失败复盘](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/archive/legacy/training-failure-v1.md)。数据卡列出 Apache-2.0 和 CC-BY-NC-2.0，需按文件核对条款。 |
| [SmolLM-Corpus / Python-Edu](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/blob/3ba9d605774198c5868892d7a8deda78031a781f/README.md) | 早期代码配方试验。上游要求参照 The Stack v2；本地索引缺逐仓库许可，记录为 `original-license-unresolved`，未用于本轮正式代码训练。 |
| 96 张 ALLaVA 图片 | 早期 Kimi/Qwen 图文流程诊断，不代表首阶段正式视觉库存。 |

## 在本地构造数据

离线试用可运行[来源模型示例](quickstart.md)或 [MF1 示例](minifrontier1.md)，由命令生成数据。准备公开语料需要网络和 `data` extra；下面演示固定评测集准备与已有候选的合并：

```bash
uv sync --locked --extra data
uv run python -m minifrontier.data.evaluation --output data/base-evaluation-v1
uv run python -m minifrontier.data.pretraining merge \
  --inputs data/text-candidate-v1 data/code-candidate-v1 \
  --evaluation data/base-evaluation-v1 --output data/base-candidate-v1 \
  --max-gib 12
```

`--inputs` 需要预先构造、使用同一参考 tokenizer 的候选目录，每次输出到新目录。合并保留已有留出组，同源组连接时 test 优先于 val；得到候选库存后，再绑定正式 tokenizer 和阶段编码。`data/` 不随 Git 仓库或安装包分发。

## 从原始 UltraChat 恢复多轮对话

2026 年 11 月 9 日的迁移保留旧训练库中的全部 32,953 条英文对话，训练、验证、测试分别为 32,305、308、340 条。转换器按 Parquet 行组和行号读取原始角色，逐条比对 prompt_id、原文与规范化文本哈希、sample_id 以及冻结划分。原文有一处 NUL 字符，训练文本删除该字符，记录它在原回合中的位置。[固定版 UltraChat 分片](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/blob/8049631c405ae6576f93f445c6b8166f76f5505a/data/train_sft-00002-of-00003-ee46ed25cfae92c6.parquet)

从仓库根目录运行以下命令。DATA 指向历史训练数据根目录，UPSTREAM 指向固定分片所在目录，OUT 指向新产物的父目录。第一条命令生成单独的规范对话库及 64K 词表分片；第二条命令把新对话放回旧数据中的对应位置，逐段校验其余 463,819 个样本的 token 和标签字节。

```bash
python -m scripts.rebuild_ultrachat \
  --corpus "$DATA/pretraining-canonical-text-v2" \
  --previous "$DATA/pretraining-text-64k-v5" \
  --parquet "$UPSTREAM/train_sft-00002-of-00003-ee46ed25cfae92c6.parquet" \
  --output "$OUT/ultrachat-dialogue"

python -m scripts.merge_ultrachat \
  --previous "$DATA/pretraining-text-64k-v5" \
  --restored "$OUT/ultrachat-dialogue/encoded" \
  --output "$OUT/pretraining-text-64k-aligned"
```

MF1 可以直接从第一条命令生成的 corpus 编译 32K 分片。把词表和模型配置一同交给原生编码器，才能得到与聊天入口相同的角色和回答边界。

```bash
python - "$OUT/ultrachat-dialogue/corpus" "$DATA/pretraining-mf1-text-v4/tokenizer.json" "$OUT/mf1-ultrachat" <<'PYCODE'
import json
import sys
from pathlib import Path
from minifrontier.data.minifrontier1_encoding import encode_canonical_text
from minifrontier.models.factory import mf_config

config = mf_config(json.loads(Path("configs/minifrontier1/model_228m_native.json").read_text()))
encode_canonical_text(sys.argv[1], sys.argv[2], sys.argv[3], config)
PYCODE
```

同一批对话共有 104,086 个助手回合。64K 版本对助手正文与回答 EOS 计算损失，共 31,288,602 个监督 token。MF1 的 32K 编码在助手角色后加入本族的 final 标记并监督它，共 33,169,964 个监督 token。MF1.0 和 MF1.1 共享这份学习数据并各自校验配置。下表按完整会话计数，每个单元格依次为训练、验证、测试的准入条数。

| 上下文长度 | 64K 词表 | MF1 32K 词表 |
|---:|---:|---:|
| 384 | 1,189 / 13 / 16 | 944 / 11 / 11 |
| 512 | 2,742 / 34 / 34 | 2,310 / 31 / 26 |
| 1,024 | 13,771 / 146 / 159 | 12,380 / 131 / 143 |
| 2,048 | 29,482 / 274 / 318 | 28,723 / 265 / 301 |
| 4,096 | 32,292 / 308 / 340 | 32,267 / 308 / 340 |
| 8,192 | 32,305 / 308 / 340 | 32,305 / 308 / 340 |

所有对话完整写盘，训练器在选定上下文内取能放下的会话。用 384 token 训练时，这批数据只有约 3%–4% 的训练会话可用。普通网页、数学与代码文档沿用各自的续写窗口。运行后的 rebuild-audit.json 列出每档准入与扣除的监督 token，合并目录下的 corpus-manifest.json 记录每个划分的复用量和校验值。
