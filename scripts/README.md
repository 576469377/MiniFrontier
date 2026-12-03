# 训练与评测脚本

这些脚本从源码仓库运行。单个模型的训练入口在 `minifrontier` 命令下，见[操作指南](../docs/guides/README.md)。本目录主要用于准备语料、组织多次运行和评估已有检查点。

| 用途 | 入口 |
|---|---|
| 从聊天样本准备 SFT 数据 | [prepare_chat_sft.py](prepare_chat_sft.py) |
| 建立图像与标题的训练集，为 V4.1 接续视觉课程 | [prepare_v41_caption_pairs.py](prepare_v41_caption_pairs.py) · [prepare_v41_continuation.py](prepare_v41_continuation.py) · [视觉课程](../docs/guides/v41-vision-curriculum.md) |
| 汇总运行步数、验证损失和检查点位置 | [training_status.py](training_status.py) |
| 把多项独立训练分配到多张 GPU | [run_exclusive_gpu_queue.py](run_exclusive_gpu_queue.py) · [计划格式](../docs/operations/exclusive-gpu-queue.md) |
| 比较 SFT 与 DPO 检查点的验证损失及固定提示输出 | [evaluate_checkpoints.py](evaluate_checkpoints.py) |
| 检查安装后的 wheel 与离线示例 | [check_installed_wheel.py](check_installed_wheel.py) |

例如，在仓库根目录运行以下命令，可查看 `outputs/` 下的训练。把路径换成某个阶段目录即可缩小范围。

```bash
uv run python -m scripts.training_status --root outputs
```
