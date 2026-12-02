# MiniInkling-2 的中文最小句对评测

同一个模型分别读一个可接受的中文句子和它的最小改写。SLING 检查模型能否偏好可接受的版本，覆盖量词与名词搭配、体标记、指代、关系从句等现象。这里使用 Song 等人在 EMNLP 2022 发布的普通话基准，固定抽取 2,432 对。结果描述指定权重对这些句对的偏好，日常对话与自由写作需要另行测量。[论文及评分协议](https://aclanthology.org/2022.emnlp-main.305/) · [官方数据版本](https://github.com/Yixiao-Song/SLING_Data_Code/tree/824aaeaf5fc1065916f1b2316bb68a12cfc98c41)

| 模型 | 预训练预测位置 | 九类现象等权，随机 → 训练后 | 逐题等权，随机 → 训练后 |
|---|---:|---:|---:|
| 教学版 1.59M，2,048 步 | 2,080,768 | 50.35% → **57.87%** | 1,418 → 1,233 / 2,432（58.31% → 50.70%） |
| 参考版 24.89M，1,024 步 | 260,096 | 50.27% → **53.79%** | 1,053 → 1,091 / 2,432（43.30% → 44.86%） |

每行比较同配置、同分词器的 seed 42 随机状态与训练终点。两条课程训练预算相差八倍。教学版的两种平均给出相反方向，因为性别和数指代合计占 38 个范式中的 18 个，占全部题目的 47.4%。教学版在数指代上从 81.25% 降到 27.60%，在疑问词前置上从 24.22% 升到 100%。单个聚合分数会遮住这种差异。[逐类、逐范式、配对变化与权重摘要](miniinkling2-chinese.json)

## 固定样本与评分

- 使用官方提交 `824aaeaf5fc1065916f1b2316bb68a12cfc98c41`，选取 38 个不同的范式文件，每个有 1,000 对。两份带 `_v2` 的替代文件不重复计入。论文用性别指代、数指代两类汇总 `Anaphor`，后者对应仓库的 `Anaphor/Plural`。38 个范式含 30 个测试范式和 8 个性别或数偏好对照范式。
- 每个文件按 `SHA256("sling-2022-v1" + NUL + 范式路径 + NUL + 十进制题号)` 取哈希最小的 64 对。范式路径相对 `SLING_Data/` 且不含扩展名。所有模型使用相同的题号，选中清单的 SHA-256 为 `d04b00b02d8fa483531a610fbdd067ededcf533755d4ecabc2498699a7e4263a`。
- 用 BOS 预测整句 BPE token，含标点，略去 EOS。计算每个 token 的平均对数概率，正确句严格高于另一句才计分，等价于困惑度严格更低。两道官方题的两句话逐字相同，计作平分，保留在分母中。随机二选一的期望准确率为 50%。
- 主指标先在每个范式内算准确率，然后在每种现象内等权平均范式，最后等权平均九种现象。这与论文表 5 按现象汇总的口径一致。表中也给出每道题权重相同的结果。本次题数占 38,000 对的 6.4%，不与论文全量成绩直接排名。
- 两个模型均使用三圈、相同的 4,096 词表。这批句对的一轮评分共预测 67,235 个 token。在 175 的 AMD EPYC 7542 上，四个物理核、FP32、batch 48、已缓存原始数据时，教学版单组约 13–14 秒，参考版约 43–46 秒，包含下述文档重叠检查。[评测实现](../../minifrontier/evaluation/miniinkling2_sling.py)

## 训练数据重叠

将每个句子的字符作 NFKC 归一化、大小写折叠，再保留字母、数字及汉字，在每篇训练或验证文档内检查连续整句。两版本使用同一批 4,000 篇训练文档与 160 篇验证文档。三道题的至少一侧命中训练文档，验证文档零命中。去掉三题后，教学版主指标为 50.32% → 57.85%，参考版为 50.28% → 53.76%。这项检查覆盖整句，未检测更短片段或近义改写。[命中题号及语料摘要](miniinkling2-chinese.json)

## 在 CPU 上复现

在仓库根目录设置训练权重、对应分词器和数据目录。第一次运行会从作者仓库下载固定版本，约 1.3 MB。原始报告含每道题的编号、两句各自的平均 token 对数概率与长度，可复算任意范式。

```bash
r=outputs/miniinkling2-20261203/reference-single-gpu0
corpus=outputs/miniinkling2-20261203/data
eval_sling() {
    uv run minifrontier inkling2 evaluate --suite sling --device cpu \
        --checkpoint "$r/latest.pt" --tokenizer "$r/tokenizer.json" \
        --check-corpus "$corpus/pretrain.train.jsonl" \
        --check-corpus "$corpus/pretrain.val.jsonl" \
        --batch-size 48 --threads 4 "$@"
}
eval_sling --initial-seed 42 --output outputs/miniinkling2-eval/sling-reference-step0.json
eval_sling --output outputs/miniinkling2-eval/sling-reference-step1024.json
```

官方 SLING 仓库根目录使用 MIT 许可证。作者主要用 Chinese Treebank 9.0 的人工分析结构和语言学模板生成句对。Treebank 原始语料由 LDC 单独授权。MiniFrontier 记录题号、哈希和评测结果，从作者仓库读取测试句。[SLING 仓库许可证](https://github.com/Yixiao-Song/SLING_Data_Code/blob/824aaeaf5fc1065916f1b2316bb68a12cfc98c41/LICENSE.md) · [Chinese Treebank 9.0 来源与授权](https://catalog.ldc.upenn.edu/LDC2016T13)
