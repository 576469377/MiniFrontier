# 在本地比较两个检查点

工作台从本机的训练输出目录读取权重。选定检查点、输入一句提示，再切到另一份权重重复生成，就能并排观察同一问题的两次回答。图像和视频使用下方的 MF1 媒体工作台。

## 固定提示，比较文本生成

先运行一次[文本 quickstart](quickstart.md)或准备自己的训练检查点。从仓库根目录启动，然后在浏览器打开 `http://127.0.0.1:7860`。

```bash
uv run minifrontier demo --root outputs --device cpu --include-experiments --port 7860
```

1. 在「选择检查点」里选中第一份权重，到「当前权重」确认模型、阶段和保存步数。`--root` 指向保存训练运行的目录，`--include-experiments` 会将教学模型也列入选择范围。
2. 在「测试输入」中写下同一句开头，例如「研究发现」。预训练模型用续写模式，对话微调模型可选择聊天模式。
3. 设置 Temperature 为 0、最多生成 16 个 token，点击「生成」。切换到第二份权重，保留提示、模式和生成设置，再运行一次。
4. 在「生成记录」中勾选两条，点击「对比」。查看第一个分歧、重复的片段及停止原因。页面暂存最近 20 条记录，刷新前可选「导出 JSON」保存。

[![检查点工作台的对比视图。两个 MiniInkling-2 教学模型接到同一段开头，左、右两栏分别展示实际生成记录。](../assets/checkpoint-workbench.webp)](../assets/checkpoint-workbench.webp)

上图固定了输入、解码方法和 2,048 次训练更新。三圈 MiniInkling-2 重复「创新发展」，单圈重复「在此外」。一次续写能定位具体差异，要比较两种循环深度，还可以查看同一对权重在完整英语测试集上的表现。[一圈与三圈的留出测量](../experiments/miniinkling2-training.md#同样的数据训练一圈还是三圈)

在 GPU 上比较时，`--gpu 0` 选择物理卡 0，`--device cuda:0` 选择对当前进程可见的第一张卡。通用工作台逐条处理请求，每次生成后释放本次加载的权重。

## MF1 图片与视频

下例加载[MF1 指南导出的模型](minifrontier1.md#导出和诊断-demo)。启动后打开 `http://127.0.0.1:7861`，在「当前权重」核对 MF1.0 或 MF1.1 的版本。教学检查点使用 `--allow-unqualified` 进入本地诊断。

```bash
uv run minifrontier mf1 demo --checkpoint outputs/mf1-export/model.pt \
  --device cpu --port 7861 --allow-unqualified
```

上传图片或视频，输入问题，选择 direct 或 thinking，再检查输入预算。预览列出实际图像尺寸、视频采样帧和视觉 token 数量。确认后执行生成。想知道回答是否真的依赖图像，可以固定问题，只换另一张图，重新检查输入并生成。[换图示例](learning-path.md#看图时模型用了什么)

该工作台在启动时将一份检查点常驻内存。需要比较另一个保存步时，用新文件重启服务并刷新页面。

## 在命令行延续一段对话

工作台将每次提交作为独立实验。连续追问时，可把完整历史交给 `--messages`。数组按时间顺序写入助手的原始回答，最后一项是新的用户问题或工具结果。下面复用 MiniQwen4 的小示例权重。

```bash
uv run minifrontier generate --checkpoint outputs/quickstart-cpu/miniqwen4/sft/model.pt \
  --device cpu --max-new-tokens 16 --messages '[
    {"role":"user","content":"请记住编号 GX-714。"},
    {"role":"assistant","content":"记住了。"},
    {"role":"user","content":"刚才的编号是什么？"}
  ]'
```

Python 入口 `respond(model, tokenizer, messages=turns)` 和 `POST /api/generate` 接受同样的消息数组。HTTP 调用使用页面返回的模型标识和版本，将生成请求中的 `prompt` 替换为 `messages`。采用 control-v1 的历史对话可附带助手的 `reasoning`、`tool_calls` 和 `role: "tool"` 的观察。MF1 的 `mf1 generate --messages` 使用自己的助手 `channel`（`final`、`thinking` 或 `tool_call`）。单轮媒体问题与原始文本续写用 `--prompt`。
