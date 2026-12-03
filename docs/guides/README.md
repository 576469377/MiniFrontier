# 操作指南

第一次使用 MiniFrontier，先[安装并检查模型目录](installation.md)，然后选择一个实验。下面三条路线都可以从 CPU 开始。

| 第一次训练 | 用什么数据 | 完成后可以检查什么 |
|---|---|---|
| [MF1 图文训练](learning-path.md) | 本地生成的文字、色块图像和视频帧 | 一条样本怎样编码，哪些位置参与损失，检查点如何回答同一个问题 |
| [MiniInkling-2 循环模型](miniinkling2.md#在个人机器上训练) | 公开文本样本或自己的 JSONL | 共享中间层执行一圈或三圈时的验证损失和语法偏好 |
| [Kimi、Qwen、DeepSeek-V4 文本训练](quickstart.md) | 本地生成的加法题 | 预训练暂停后能否恢复、SFT 使用哪份权重、生成如何结束 |

## 接入自己的实验

| 任务 | 指南 |
|---|---|
| 选择语料、固定版本和划分 | [数据来源与处理](data-sources.md) |
| 训练、恢复和导出 MF1.0 或 MF1.1 | [MF1 训练与推理](minifrontier1.md) |
| 配置 Kimi、Qwen 或 DeepSeek-V4 的主训练 | [来源模型训练](training.md) |
| 选择视觉塔的初始化与训练顺序 | [六个模型的视觉配方](visual-recipes.md) |
| 分阶段训练 DeepSeek-V4.1 视觉塔 | [V4.1 视觉课程](v41-vision-curriculum.md) |
| 准备指令对话、奖励任务或领域教师 | [来源模型后训练](posttraining-adaptation.md) |
| 用冻结的目标模型训练草稿并做投机采样 | [草稿训练与推理](draft-adaptation.md) |
| 对比两份权重，或检查图片和视频的输入预算 | [本地检查点工作台](demo-experiments.md) |

要查看运行中的步数或已落盘的权重，使用[训练进度与恢复指南](../operations/experiment-management.md)。模型结构和已有测量分别见[文档首页](../README.md)和[实验结果](../experiments.md)。
