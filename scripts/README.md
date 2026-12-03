# 从训练到评测

MiniInkling-2 的数据准备、训练、断点恢复和基准评测共用 `minifrontier inkling2` 命令。第一次跑模型可以从 CPU 小配置开始，再在一张 GPU 上训练。具体的配置、数据和复现命令见[训练说明](../docs/experiments/miniinkling2-training.md)。

MF1.0 和 MF1.1 使用 `minifrontier mf1` 命令组，Kimi、Qwen 和 DeepSeek 使用 `minifrontier train`。下面的脚本用于从源码 checkout 准备数据、查看训练进度和评估检查点。在仓库根目录运行，每个入口都支持 `--help`。

| 想做的事 | 从哪里开始 |
| --- | --- |
| 整理聊天样本，准备 SFT 数据 | [prepare_chat_sft.py](prepare_chat_sft.py) |
| 准备 MiniDeepSeek-V4.1 的视觉课程 | [prepare_v41_continuation.py](prepare_v41_continuation.py) 与[视觉课程指南](../docs/guides/v41-vision-curriculum.md) |
| 看各阶段的最近步数、损失和预算 | [training_status.py](training_status.py) |
| 在多张卡上安排各自独立的单卡任务 | [run_exclusive_gpu_queue.py](run_exclusive_gpu_queue.py) 与[队列说明](../docs/operations/exclusive-gpu-queue.md) |
| 比较 SFT 与 DPO 检查点的留出损失及固定提示生成 | [evaluate_checkpoints.py](evaluate_checkpoints.py) |
| 核对本地构建的 wheel 是否能独立运行 | [check_installed_wheel.py](check_installed_wheel.py) |

例如，在当前 checkout 下查看训练记录。将最后的路径换成单个运行或一批运行的输出目录即可。

```bash
uv run python -m scripts.training_status --root outputs
```
