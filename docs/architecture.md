# 代码目录

从 `minifrontier models` 的一行输出，可以找到一个模型的配置、实现和训练入口。命令使用[模型目录](../configs/models.json)列出模型，[工厂函数](../minifrontier/models/factory.py)根据名称加载对应的配置类和模型类。

| 要改什么 | 从哪里开始 |
|---|---|
| 注意力、路由、残差或循环深度 | [models/](../minifrontier/models)，每个模型版本有自己的目录 |
| 分词、图文配对或训练样本编码 | [data/](../minifrontier/data) |
| 一次更新怎样计算损失、累积梯度并写入检查点 | [training/](../minifrontier/training) |
| 从检查点生成文本或打开浏览器工作台 | [inference/](../minifrontier/inference) |
| 用留出文本、句对或图文任务给权重打分 | [evaluation/](../minifrontier/evaluation) |
| 新增一个命令行选项 | [cli.py](../minifrontier/cli.py) 和 [commands/](../minifrontier/commands) |
| 换容量或选一条训练配方 | [configs/](../configs) |
| 准备大份语料或调度多个实验 | [维护脚本](../scripts/README.md) |

## 跟一条命令读源码

以 `minifrontier inkling2 train` 为例，[命令入口](../minifrontier/commands/inkling2.py)把参数交给训练器。一次前向会经过[循环模型](../minifrontier/models/miniinkling2)，梯度更新后写入滚动检查点。读模型时可以打开[分圈结构图](models/miniinkling2.md#从一次前向看结构)，对照同一套层在哪些位置重复执行。

## 扩展与迁移约定

同一家族的两个架构版本也可以有各自的实现。MF1.0 与 MF1.1 共用 `mf1` 命令，模型目录分别保存 GR 和 Single-Pass mHC。共享的数据处理、检查点读写和评测代码放在功能目录。固定的上游实现与许可在 [third_party/upstream](../third_party/upstream) 和[来源说明](../THIRD_PARTY_NOTICES.md)。

训练写入本地 `outputs/`。要精确接续一次更新，从原源码版本加载它的完整检查点、词表和数据清单。对外报告一次实验时，发布产生结论所需的配置、样本计数和曲线。[训练与恢复](guides/training.md#保存恢复与评估) · [现有实验](experiments.md)
