# 在多张卡上调度独立训练

已有多个训练命令时，可以把它们放进一份队列计划。一项任务使用一张物理 GPU。控制器读取计划里的 `allowed_gpu_ids`、每项任务的显存需求和前驱检查点，设备可用时启动下一项。

```bash
python -m scripts.run_exclusive_gpu_queue --plan /path/to/queue-plan.json
```

计划顶层指定 `workspace`、`allowed_gpu_ids`、`controller_sha256` 与 `main_budget_eligible`。每个任务通过 `source_root` 和 `source` 标识代码版本，通过 `inputs` 绑定输入文件的 SHA-256。

一个任务的 `id`、`output` 和 `command` 分别标识它的名称、运行目录和训练命令。命令中的 `{gpu}` 由控制器填入。控制器以 UUID 选择设备，记录进程的 PID 和启动时间。重启已有队列时，用创建该计划的源码版本和原计划文件，控制器会识别已启动的任务。若计划来自重构前，下面的命令可取回当时的控制器。先用 `sha256sum` 对照计划里的 `controller_sha256`，两者相同再运行。

```bash
git worktree add --detach ../minifrontier-queue-previous 817afd7838dc163f8453bc822557fb661d07db17
cd ../minifrontier-queue-previous
sha256sum scripts/run_exclusive_gpu_queue.py
python -m scripts.run_exclusive_gpu_queue --plan /path/to/original-queue-plan.json
```
[控制器与计划字段](../../scripts/run_exclusive_gpu_queue.py)

只训练一个模型时可以直接运行训练器。从 [MiniInkling-2 单卡示例](../models/miniinkling2.md#在一张消费级显卡上运行-12-层版) 或 [MF1 操作指南](../guides/minifrontier1.md)进入。
