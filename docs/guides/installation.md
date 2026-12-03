# 安装 MiniFrontier

在 Linux 与 Python 3.11–3.13 上，从 Git checkout 安装即可运行仓库中的例子。下面的命令会安装锁文件里的项目依赖和开发工具。

```bash
git clone https://github.com/576469377/MiniFrontier.git
cd MiniFrontier
uv sync --locked --extra dev
uv run minifrontier models
```

命令会显示各个模型的配置与实现位置。接下来可以在 CPU 上[训练和生成第一个图文示例](../../README.md#快速开始)，或[训练一个共享层的循环模型](../models/miniinkling2.md#在个人机器上训练)。

## 选择可选依赖

| 想做什么 | 安装选项 |
|---|---|
| 准备公开语料，或读取 WikiText-2 的 Parquet 文件 | `--extra data` |
| 使用 CUDA KDA 训练内核 | `--extra training` |
| 用 TensorBoard 看本地曲线 | `--extra monitoring` |

把需要的选项放到同一条 `uv sync --locked` 命令中。PyTorch 的纯 CPU 安装与单卡配置见 [MiniInkling-2 指南](../models/miniinkling2.md#只安装-cpu-运行环境)。

## 分发支持范围

wheel 提供模型实现、配置、推理工作台和离线交互手册。离开源码目录也能运行 `minifrontier models`、教学 quickstart 和显式配置的本地训练。正式的策略训练从 Git checkout 启动，它会读取对应版本的[原始训练方案](../training-strategies/README.md)并核对来源。

权重和语料由使用者准备。对照训练结果时可以从[已发表的实验](../experiments.md)选择同一模型和评测设置。[v0.1.0 历史版本说明](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/releases/v0.1.0.md)
