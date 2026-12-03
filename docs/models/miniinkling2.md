# MiniInkling-2

MiniInkling-2 把 Inkling 2 Mini 的深度循环缩到个人机器上。在最小配置里，模型只有四个解码层。第 2、3 层各执行三圈，各自的权重只存一份，每个 token 却要经过八次层计算。增加圈数由此成为一个可以独立改变的实验变量。[上游架构与训练报告](https://thinkingmachines.ai/news/inkling-2-mini/) · [本地实现与固定源码版本](../../minifrontier/models/miniinkling2/SOURCES.md)

## 从一次前向看结构

[![（a）教学版的三次循环。前置状态 X 送到每圈，上一圈的两个层输出另存为一组，供下一圈的两个层各自读取。](../assets/miniinkling2-loop.svg)](../assets/miniinkling2-loop.svg)
[![（b）第二圈 L₂ 先用两个和为 1 的标量加权求出 Q 消息，再用两个逐通道门把它与当前表示相加。](../assets/miniinkling2-message.svg)](../assets/miniinkling2-message.svg)

**图 1　教学版的一次前向。**（a）沿实线可追踪每一圈从前置状态 $X$ 开始，依次调用第 2、3 层。沿虚线可看到这两个层的输出怎样组成 $S_1$ 或 $S_2$，交给下一圈两个层各自读取。第 4 层接收第三圈的完整状态。（b）放大第二圈第 2 层的 Q 入口。对一个 token，先在两个旧状态之间分配读取权重，再对消息和当前表示分别施加通道门。[原始层序插图](../assets/miniinkling2-loop-path.png) · [交互式计算图](../../minifrontier/inference/web/handbook.html) · [上游图 2](https://thinkingmachines.ai/news/inkling-2-mini/#mini-loop-figure)

### 下一圈能读到什么？

教学配置每层都处在块边界。$X$ 包含前置层的隐藏表示和已保存的块残差。记 $h_l^{(t)}$ 为第 $t$ 圈第 $l$ 层的隐藏输出，则传给下一圈的状态组为 $S_t=(h_2^{(t)},h_3^{(t)})$。每个接收层各有四个可学习查询，分别服务于 Q、K、V 和专家网络。两个旧向量分别经 RMS 归一化，同时作为键和值。图 1b 的 $\alpha$ 和 $1-\alpha$ 是 Q 消息查询在这个 token 上算出的两个 softmax 权重，其加权和给出消息 $m$。[前向调度](../../minifrontier/models/miniinkling2/modeling.py)

接下来，Q 消息门从当前表示 $x$ 和 $m$ 计算两个门向量 $f$、$g$。送入归一化的向量为 $(1-f)\odot x+g\odot m$，其中 $\odot$ 表示逐通道乘法。每个通道的两个乘数可以独立变化。随机初始化时 $f=g=0$，本圈的当前表示原样通过。K、V 和专家入口各有自己的查询与门。[消息查询与门的实现](../../minifrontier/models/miniinkling2/layers.py)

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
