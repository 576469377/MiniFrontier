# 代码结构

模型计算位于 `minifrontier/models/`，数据准备、训练、推理和评估分别位于同名功能包。每个模型版本有独立的配置类和 PyTorch 模型类。命令行通过模型名称选择实现，Python 代码也可以直接构造模型。

## 从配置运行一次前向传播

下面的例子从仓库根目录读取 MiniInkling-2 的教学配置，给同一份随机初始化的权重输入四个 token。两次前向只改变共享中间层的循环次数。

```python
import torch
from minifrontier.models.factory import build_model

model = build_model("miniinkling2", "configs/miniinkling2-teaching.json").eval()
tokens = torch.tensor([[21, 22, 23, 24]])

with torch.inference_mode():
    for passes in (1, 3):
        logits = model(tokens, loop_passes=passes).logits
        print(passes, tuple(logits.shape))
```

两次输出形状都是 `(1, 4, 4096)`，分别对应批量、序列长度和词表大小。循环深度改变中间层的执行次数，模型的参数和输出维度保持一致。[配置与模型工厂](../minifrontier/models/factory.py) · [循环的前向实现](../minifrontier/models/miniinkling2/modeling.py)

## 从命令定位实现

| 代码位置 | 职责 |
|---|---|
| [cli.py](../minifrontier/cli.py) 和 [commands/](../minifrontier/commands) | 解析 `minifrontier` 命令，分派到对应训练器或推理程序 |
| [configs/](../configs) | 模型容量、模态配置和训练阶段。[模型目录](../configs/models.json)记录各个版本的入口 |
| [models/](../minifrontier/models) | 注意力、专家层、残差、输出头和推理缓存 |
| [data/](../minifrontier/data) | 读取语料、划分训练与验证集、分词和编码图文样本 |
| [training/](../minifrontier/training) | 组织批次，计算训练目标，更新参数并保存恢复状态 |
| [inference/](../minifrontier/inference) | 从检查点解码文本、处理媒体输入、提供本地工作台 |
| [evaluation/](../minifrontier/evaluation) | 对留出文本、语法句对和图文任务评分 |
| [scripts/](../scripts/README.md) | 批量数据准备、运行状态和检查点评估工具 |

沿 `minifrontier inkling2 train` 阅读时，[命令入口](../minifrontier/commands/inkling2.py)将控制交给[文本训练器](../minifrontier/training/miniinkling2.py)。训练器从预编码数据中取样，把输入送入模型，在监督位置计算损失，再把参数、优化器和数据游标写入滚动检查点。

<a id="扩展与迁移约定"></a>

## 模型版本与来源

MF1.0 和 MF1.1 共用 `minifrontier mf1` 命令，各自实现残差连接、解码器和缓存。修改某一版本的计算时，从对应模型目录及其数值测试入手。复现已有训练时，使用该检查点记录的源码、数据和分词器版本。[MF1.0 实现](../minifrontier/models/minifrontier1) · [MF1.1 实现](../minifrontier/models/minifrontier11) · [恢复说明](operations/experiment-management.md)

固定版本的上游源码保存在 [third_party/upstream](../third_party/upstream)。各模型页说明采用的机制及缩比改动，许可与署名见[第三方声明](../THIRD_PARTY_NOTICES.md)。
