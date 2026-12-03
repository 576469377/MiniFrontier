# 训练草稿模型并运行投机采样

草稿模型一次提出多个候选 token，目标模型逐个验证。两者的分布越接近，一次验证通常能保留越多候选。这里的目标是测量一份**确定的目标权重**能接受哪些候选，以及每个生成 token 的耗时怎样变化。本页适用于 MiniKimi-K3、MiniQwen4 和 MiniDeepSeek-V4。[MF1.0 草稿接口](minifrontier1.md#后训练与草稿)

## 准备训练输入

先选定训练好的目标权重。三种草稿均从目标模型已训练过的多 token 预测模块（MTP）初始化。准备与目标分词器一致的 SFT 编码，其中的 prompt 和原生媒体作为输入。训练器冻结目标，取首个助手回答前的前缀，让目标重新生成监督序列。遇到 EOS 即结束监督。

| 模型 | 草稿如何读取目标 | 训练的预测误差 |
|---|---|---|
| MiniKimi-K3 | 融合第 4、8、12 层的 AttnRes 输出，从目标的 MTP 初始化局部残差草稿 | 将自己的预测送回草稿，按 7 步 LK 分布重叠目标训练，温度为 1 |
| MiniQwen4 | 读取四路隐藏状态，经过投影、GR、MoE 和 QSA 生成未来 token | 目标回答的交叉熵与 3 步自回馈交叉熵 |
| MiniDeepSeek-V4 | DSpark 从末三层 mHC 均值取特征，每阶段由训练过的文本 MTP 初始化 | 0.1 CE、0.9 倍全词表 L1 距离和置信度 BCE，置信度目标来自分布重叠 |

## 训练与恢复

`TARGET` 指向目标检查点，`SFT_DATA` 指向对应词表的 SFT 编码目录。下面的单卡运行用 10,000 个有效草稿位置计量预算，AdamW 默认学习率为 0.0001。

```bash
CUDA_VISIBLE_DEVICES=0 uv run minifrontier train-draft \
  --target "$TARGET" --data "$SFT_DATA" --output outputs/draft-pilot \
  --draft-positions 10000 --sequence-length 1024 --rollout-tokens 64 \
  --grad-accum 4 --run-kind acceptance
```

中断后用原参数加 `--resume`，训练器从输出目录的 `checkpoint.pt` 恢复草稿、优化器、各进程随机状态和数据游标。`--steps` 可另设更新次数上限。双卡使用 `uv run torchrun --standalone --nproc_per_node=2 -m minifrontier train-draft` 作为命令前缀。正式配方另需 `--run-kind strategy`、`--strategy-plan`、`--strategy-phase`、`--strategy-evidence` 和 `--config`。

`draft.pt` 保存最终草稿，`best-draft.pt` 保存留出损失最低的版本。两者均记录目标权重的 SHA-256。目标文件经量化、重新导出或继续训练后，需要为对应权重重新训练草稿。训练配置、目标标识和分项损失见 `run.json` 与 `metrics.jsonl`。[训练实现](../../minifrontier/training/train_draft.py)

## 投机采样

```bash
uv run minifrontier generate --checkpoint "$TARGET" \
  --draft outputs/draft-pilot/best-draft.pt --draft-steps 3 \
  --prompt '请介绍一下自己。' --temperature 1 --top-p 1 --device cuda:0
```

这个入口逐条请求运行，使用温度 1 和 top-p 1。目标模型对草稿候选进行接受或拒绝。若拒绝某个位置，就从目标概率减去草稿概率的正部重新归一化后采样，并回放已接受的前缀。若所有候选都被接受，目标模型再补一个 token。接受率只统计草稿提出的候选。

测量时用同一提示、目标、采样设置和最大生成长度，分别运行纯目标模型与带草稿的模型。同时记录接受率和每个输出 token 的耗时，便能看清候选验证与前缀回放的开销。仓库提供采样和回滚的数值测试，实际加速取决于具体权重与设备。[投机采样实现](../../minifrontier/speculative.py)
