# 本地训练进度与恢复

每次训练指定独立的 `--output`。先看该目录里的步数，再看模型在固定验证集上的损失。下面的命令可在仓库根目录用于首页的 MF1 教学示例。

```bash
python -m json.tool outputs/mf1-quickstart/report.json
```

多条运行放在同一目录时，用下面的命令按模型查看。它列出正在运行的阶段，同一模型都已停止时显示最近一份。把路径换成自己的训练输出目录，`step` 是最新观察到的更新，`checkpoint_step` 是记录中已经保存的更新。

```bash
python -m scripts.training_status --root outputs
```

## 检查点与磁盘

| 训练器 | 接着训练时使用 | 能从哪里看到进度 |
|---|---|---|
| MiniInkling-2 | 运行目录里的 `latest.pt`，带权重、优化器、样本游标和随机状态 | `status.json` 中的步数、预测位置及验证损失 |
| MF1.0 / MF1.1 | 对应阶段目录下的 `checkpoint.pt` | 该阶段的 `metrics.jsonl`、`status.json` |
| Kimi、Qwen、DeepSeek | 对应模型和阶段的 `checkpoint.pt` | `metrics.jsonl` 中的训练与验证事件，`status.json` 中的 token ledger |

一次恢复要使用与检查点匹配的源码、分词器和数据。MiniInkling-2 的 `--checkpoint-every` 控制滚动覆盖的间隔，保存时需要能同时容纳旧文件和正在写的新文件。[MiniInkling-2 恢复示例](../models/miniinkling2.md#在个人机器上训练) · [MF1 操作指南](../guides/minifrontier1.md) · [来源模型恢复与评估](../guides/training.md#保存恢复与评估)

## TensorBoard

如果已安装 `monitoring` extra，选择写有事件文件的运行目录，在本机查看 loss 和吞吐曲线。

```bash
uv run tensorboard --logdir outputs --host 127.0.0.1
```

[单卡队列](exclusive-gpu-queue.md) · [哪些实验有可比较的测量](../experiments.md)
