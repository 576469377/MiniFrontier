# 从一条样本开始

第一次训练 MiniFrontier，可以从一张图和一个问题开始。在 CPU 上跑完 MF1.0 的短训练，打开检查点，再换一张图，看模型会不会换答案。[跟着示例做](guides/learning-path.md) · [返回项目首页](../README.md)

## 选择你的实验

| 你想弄清什么？ | 动手入口 |
|---|---|
| 同一组层多算两圈，文本预测会变好吗？ | [用 MiniInkling-2 训练单圈和三圈](models/miniinkling2.md#在个人机器上训练) · [读训练曲线与外部基准](experiments.md) |
| 图像在哪里进入语言模型？ | [沿 MF1.1 的原图读一遍前向](models/minifrontier11.md) · [用 MF1 训练并生成](guides/minifrontier1.md) |
| Kimi、Qwen 和 DeepSeek 的缩比实现怎样跑起来？ | [运行各家的 CPU 示例](guides/quickstart.md) · [接入数据并训练](guides/training.md) |
| 一座视觉塔怎样接到稀疏主干上？ | [V4.1 的图文对比、临时解码器与联合训练](guides/v41-vision-curriculum.md) |
| 怎样用我自己的数据？ | [语料、留出集与许可](guides/data-sources.md) · [训练、推理和评估指南](guides/README.md) |

## 模型结构与阅读顺序

| 模型 | 值得沿着图追踪的计算 |
|---|---|
| [MiniInkling-2](models/miniinkling2.md) | 同一个 token 在下一圈读到哪些状态，共享权重在哪里再次被调用 |
| [MiniFrontier1.0](models/minifrontier1.md) 和 [MiniFrontier1.1](models/minifrontier11.md) | 图文输入如何汇合，四路残差怎样在层间传递 |
| [MiniQwen4](models/miniqwen4.md) | GDN 与 QSA 怎样读取历史，PLE 怎样进入主干 |
| [MiniKimi-K3](models/minikimik3.md) | KDA 与 MLA 交替时，路由器怎样把 token 分给专家 |
| [MiniDeepSeek-V4](models/minideepseekv4.md) 和 [V4.1](models/minideepseekv41.md) | 滑动窗口与压缩历史，跨层读取改变了哪些计算 |

[代码目录](architecture.md) · [检查点工作台](guides/demo-experiments.md) · [本地训练进度与恢复](operations/experiment-management.md)
