# 安装 MiniFrontier

MiniFrontier 使用 Python 和 PyTorch。以下命令适用于 Linux、Python 3.11–3.13 和 uv。运行 CPU 教学模型需要代码与依赖，示例数据由程序在本地生成。[uv 安装方法](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/576469377/MiniFrontier.git
cd MiniFrontier
uv sync --locked
uv run minifrontier models
```

最后一条命令输出 JSON 格式的模型目录。找到要使用的模型，查看其配置路径与 PyTorch 实现。首次训练可选择 [MF1 图文示例](minifrontier1.md#离线最小示例)或[三个来源模型的文本示例](quickstart.md)。

## 选择可选依赖

在同一条 `uv sync --locked` 命令中列出本次运行需要的 extra。例如，准备用 CUDA 内核训练，并从 Parquet 读取公开语料时，运行 `uv sync --locked --extra training --extra data`。

| Extra | 用途 |
|---|---|
| `training` | CUDA KDA 等训练算子所需的 FLA 依赖 |
| `data` | 从公开来源准备语料、处理 Parquet，或运行 WikiText-2 评测 |
| `monitoring` | 用 TensorBoard 读取训练事件 |
| `dev` | 运行测试、静态检查和构建分发包 |

磁盘有限且只使用 CPU 时，可以按 [CPU 版 PyTorch 安装示例](miniinkling2.md#只安装-cpu-运行环境)建立独立环境。

## 分发支持范围

源码检出提供模型、训练入口、开发脚本和原始训练方案。使用 `--run-kind strategy` 的训练会读取方案并核对 Git 版本，应从对应的源码检出启动。

本地构建的 wheel 包含七个版本的模型代码与配置、本地推理工作台和交互手册。安装后可在源码目录外运行 `minifrontier models`、教学用 quickstart，以及传入显式配置的数据和训练命令。预训练权重和原始语料由运行者提供。[原始方案](../training-strategies/README.md) · [数据来源](data-sources.md)
