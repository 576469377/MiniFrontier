# MiniInkling-2

MiniInkling-2 把 Inkling 2 Mini 的深度循环缩到个人机器上。在最小配置里，模型只有四个解码层。第 2、3 层各执行三圈，各自的权重只存一份，每个 token 却要经过八次层计算。增加圈数由此成为一个可以独立改变的实验变量。[上游架构与训练报告](https://thinkingmachines.ai/news/inkling-2-mini/) · [本地实现与固定源码版本](../../minifrontier/models/miniinkling2/SOURCES.md)

## 从一次前向看结构

[![第 1 层的输出分给三圈。每圈复用第 2、3 层，后两圈通过虚线读取上一圈的状态。只有最后一圈接到第 4 层。](../assets/miniinkling2-loop.svg)](../assets/miniinkling2-loop.svg)

沿实线读，每圈都从第 1 层的输出开始，再顺序执行第 2、3 层。同一列的三次调用共用一份权重。沿虚线读，第 2、3 层各自查询上一圈保存的状态，把消息送入当前计算。第三圈结束后，第 4 层才把结果交给输出头。[原始层序插图](../assets/miniinkling2-loop-path.png) · [交互式计算图](../../minifrontier/inference/web/handbook.html) · [前向调度](../../minifrontier/models/miniinkling2/modeling.py)

### 下一圈能读到什么？

每个中间层都有四组查询，用来读取上一圈中间块保存的残差状态以及该圈最后的隐藏状态。四条消息分别送到查询 Q、键 K、值 V 和专家网络的输入。每个入口的门独立学习两个量，决定保留多少当前表示，以及混入多少跨圈消息。初始化时消息门关闭，从头训练可以观察模型怎样利用这些信息。[消息查询与门](../../minifrontier/models/miniinkling2/layers.py)

逐 token 生成时，同一个物理层在三圈里收到不同的表示。因此，每次层调用各自保存注意力的键值和短卷积状态。把同一段文本一次送入模型，再拆成多段按序追加，测试可以比较两种方式得到的 logits。[生成缓存](../../minifrontier/models/miniinkling2/cache.py) · [整段与增量解码测试](../../tests/test_miniinkling2.py)

### 三个缩比配置

| 配置 | 文本参数 | 词表 | 前置层 + 中间层 × 圈数 + 收尾层 | 每个 token 的层调用数 |
|---|---:|---:|---|---:|
| [教学版](../../configs/miniinkling2-teaching.json) | 1,589,952 | 4,096 | 1 + 2 × 3 + 1 | 8 |
| [12 层小词表版](../../configs/miniinkling2-24m.json) | 24,889,600 | 4,096 | 3 + 6 × 3 + 3 | 24 |
| [12 层完整词表版](../../configs/miniinkling2.json) | 33,032,448 | 20,000 | 3 + 6 × 3 + 3 | 24 |
| [上游 Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/config.json) | — | — | 6 + 12 × 3 + 6 | 48 |

两个本地 12 层版的隐藏宽度均为 256，参数差异来自词嵌入和输出投影。三份配置都从随机权重训练。固定一份配置，只增加圈数，独立参数量维持不变，计算时间与训练时需要保存的激活则会增加。

## 一圈和三圈学到了什么？

两份教学模型从相同的初始参数出发，按相同顺序各训练 2,080,768 个预测位置。一份训练及评测都用一圈，另一份始终用三圈。在 WikiText-2 上，两组的预测成本分别为 2.7386 和 2.7266 bits/byte。在 BLiMP 的 67,000 对英语句子中，答对数从 35,237 降至 34,702。多算两圈对这两项任务的影响方向不同。完整报告给出了两组的验证损失差、三圈模型的训练曲线、中文句法结果和逐范式计数。[循环深度对照实验](../experiments/miniinkling2-training.md)

## 视觉输入

模型也支持可选的视觉塔。图像先分块并编码，再投影到语言模型宽度，插入提示词中的图像位置。带视觉塔的检查点可以用 `minifrontier generate --image PATH` 读取单图。上表三个本地配置均训练文本。[图像处理](../../minifrontier/models/miniinkling2/processing.py) · [视觉编码与投影](../../minifrontier/models/miniinkling2/vision.py)

## 在个人机器上训练

训练指南从公开语料开始，依次演示准备分词器、写入和恢复滚动检查点、生成文本及外部评测。[从 CPU 训练 159 万参数版开始](../guides/miniinkling2.md#在个人机器上训练)

| 操作 | 对应章节 |
|---|---|
| <a id="只安装-cpu-运行环境"></a>安装 CPU 版 PyTorch | [独立 CPU 环境](../guides/miniinkling2.md#只安装-cpu-运行环境) |
| <a id="在一张消费级显卡上运行-12-层版"></a>复用 4,096 词表 | [单卡训练 12 层版](../guides/miniinkling2.md#在一张消费级显卡上运行-12-层版) |
| <a id="用梯度累积训练-3303-万参数版"></a>用 20,000 词表扩大模型 | [单卡梯度累积](../guides/miniinkling2.md#用梯度累积训练-3303-万参数版) |
| <a id="用三个外部基准检验训练"></a>评测文本预测与中英文语法 | [选择评测集](../guides/miniinkling2.md#用三个外部基准检验训练) |
| <a id="用自己的数据比较一圈和三圈"></a>复做配对实验 | [用自己的数据比较一圈和三圈](../guides/miniinkling2.md#用自己的数据比较一圈和三圈) |
