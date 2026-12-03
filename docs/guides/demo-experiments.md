# 在浏览器中比较检查点

给两份权重同一句提示，输出会怎样变化？本地工作台可以查看七个模型版本，选择一个检查点生成文本，再把两次结果并排放在一起。

[![本机 CPU 上的检查点工作台。两个教学模型都读到「研究发现」，中间两栏显示一圈与三圈模型的实际续写。](../assets/checkpoint-workbench.webp)](../assets/checkpoint-workbench.webp)

**同一提示，两种续写。** 两个教学模型都训练了 2,048 步，用贪心解码续写最多 16 个 token。三圈模型重复了「创新发展」，单圈模型重复了「在此外」。如果想知道这种差异在更多句子上是否成立，可以接着看[同一组权重规模下的英语测量](../experiments/miniinkling2-training.md#同样的数据训练一圈还是三圈)。

## 启动实验浏览器

在仓库根目录启动服务，打开 `http://127.0.0.1:7860`。下面的命令也会显示 quickstart 的权重。

```bash
uv run minifrontier demo --root outputs --device cpu --include-experiments --port 7860
```

`--root` 指向存放运行的目录。正式训练与教学实验各有一个筛选范围。需要使用 GPU 时，把 `--device cpu` 换成 `--gpu 0` 以选择物理卡 0，或用 `--device cuda:0` 选择第一张对进程可见的卡。

## 比较同一句提示的两次生成

1. 打开「选择检查点」，从运行范围里选中一份权重。模型名称、阶段与保存步数会出现在「当前权重」中。
2. 在「测试输入」里写一段开头，例如「人工智能是一种」。预训练权重使用文本续写，经过对话微调的权重也可以使用对话模板。
3. 设定最大生成长度，用贪心解码（Temperature 为 0）生成一条记录。切换检查点，沿用相同提示和设置，再生成一次。
4. 勾选两条记录进行对比。除了读输出，也看模型在哪里停止。要在刷新后留存提示、参数和输出，选择「导出 JSON」。

工作台按使用时实际加载的权重记录结果。MiniInkling-2 还可以比较同一组层循环一圈和三圈的效果。[循环结构与基准](../models/miniinkling2.md) · [换图后如何读模型的回答](learning-path.md#看图时模型用了什么)

## MF1 图片与视频

准备好 MF1.0 或 MF1.1 检查点或导出文件后启动，页面会显示实际模型版本：

```bash
uv run minifrontier mf1 demo --checkpoint outputs/mf1-export/model.pt \
  --device cpu --port 7861 --allow-unqualified
```

导出方法见 [MF1 指南](minifrontier1.md#导出和诊断-demo)。打开 `http://127.0.0.1:7861`，添加图片或视频，在对话模式下选择 direct/thinking 并设置生成预算；纯文本也可使用续写模式。

先检查输入预算，页面会显示实际图像尺寸、采样帧和视觉 token 占用，再执行生成。修改提示、媒体或参数后须重新检查；视频由浏览器抽帧，模型只处理列出的帧。

此入口在启动时加载并绑定一个检查点，详情和生成记录显示该版本。磁盘上的文件随后被替换不会更新内存中的模型；切换权重需重新启动并刷新页面。

实验浏览器的生成请求串行执行，单次完成后释放加载的权重与 CUDA 缓存；独立 MF1 媒体 Demo 持续保留启动时的模型。两者均不更新训练权重或改写训练状态。

## 在同一段对话中追问

网页每次提交一项独立实验。命令行可用 `--messages` 提供完整的文本对话，最后一条是用户问题或工具结果。上一轮助手的原文也要放进数组。

```bash
minifrontier generate --checkpoint "$CHECKPOINT" --messages '[
  {"role":"user","content":"请记住编号 GX-714。"},
  {"role":"assistant","content":"记住了。"},
  {"role":"user","content":"刚才的编号是什么？"}
]'
```

Python 入口 `respond(model, tokenizer, messages=turns)` 和 `POST /api/generate` 使用同一数组。HTTP 请求沿用页面返回的模型标识与版本，将 `prompt` 字段替换为 `messages`。MF1 的专用生成命令也接受 `--messages`。图片、视频或原始文本续写沿用单轮 `--prompt`。

control-v1 的历史按训练格式传入：已有推理放在助手的 `reasoning` 字段，调用放在 `tool_calls`，执行结果是 `role: "tool"` 的文本消息。MF1 使用自己的助手 `channel`（`final`、`thinking` 或 `tool_call`）。
