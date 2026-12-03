# 查看训练进度与恢复点

在仓库根目录运行状态命令，`--root` 可指向单个运行目录或包含多次训练的父目录。

```bash
uv run python -m scripts.training_status --root outputs
```

命令先输出磁盘余量，再按模型列出运行状态。本机有多个活跃阶段时分别显示。某个模型的所有阶段都停止后，显示最近一份记录。

| 字段 | 含义 |
|---|---|
| `step` | 训练日志或保存状态中可确认的最新更新步 |
| `checkpoint_step` | `status.json` 记录的保存步。两次写盘之间，日志可以领先于检查点 |
| `training_nll` | 最近训练批次的语言建模损失 |
| `validation` | 该运行记录的最近一次验证。比较损失时应使用相同验证集与计分口径 |

## 检查点与磁盘

| 模型 | 继续同一阶段所需文件 | 运行记录 |
|---|---|---|
| MiniInkling-2 | 运行目录中的 `latest.pt` | `status.json` 记录步数、预测位置数及固定验证集损失 |
| MiniFrontier1.0 / 1.1 | 对应阶段目录中的 `checkpoint.pt` | `metrics.jsonl` 记录更新，`status.json` 记录保存状态 |
| Kimi、Qwen、DeepSeek | 对应阶段目录中的 `checkpoint.pt` | `metrics.jsonl` 记录训练与验证事件，`status.json` 给出该阶段的 token 计数 |

启动恢复时使用原训练所记录的源码、分词器和数据。滚动保存要先写出新文件，再替换旧文件，因此写入时磁盘需要留出一份检查点的空间。MiniInkling-2 可通过 `--checkpoint-every` 设置保存间隔。[MiniInkling-2 恢复示例](../guides/miniinkling2.md) · [MF1 操作指南](../guides/minifrontier1.md) · [来源模型恢复与评估](../guides/training.md#保存恢复与评估)

## TensorBoard

对于写入 TensorBoard 事件文件的运行，安装 `monitoring` extra 后执行以下命令，在本机浏览器打开终端给出的地址。将 `outputs` 缩小为一个具体运行目录，可以只查看该次训练的曲线。

```bash
uv run --extra monitoring tensorboard --logdir outputs --host 127.0.0.1
```
