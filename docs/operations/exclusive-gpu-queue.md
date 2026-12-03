# 单卡任务队列

当几份独立训练可以并行时，`run_exclusive_gpu_queue` 从一组物理 GPU 中为每个任务选择一张卡。任务的命令、输出、输入文件和源码版本由同一份 JSON 计划描述。只运行一个模型时，直接使用对应的[训练命令](../guides/README.md)。

## 执行已有计划

在创建计划的源码版本中运行以下命令，把 `PLAN` 换成实际文件路径。

```bash
PLAN=/path/to/queue-plan.json
uv run python -m scripts.run_exclusive_gpu_queue --plan "$PLAN"
```

| 计划内容 | 用途 |
|---|---|
| `workspace`、`controller_sha256` | 定位工作区和执行该计划的控制器版本 |
| `allowed_gpu_ids` | 指定物理卡号。常规任务可限定其中的子集，正式阶段任务用 `gpu_id` 指定一张卡 |
| 任务的 `id`、`command`、`output` | 标识一次运行，给出实际命令及独立输出目录 |
| 任务的 `memory_gib`、`reserve_gib` | 估计显存用量并留出余量 |
| 任务的 `source_root`、`source`、`inputs` | 将运行绑定到代码版本和输入文件的 SHA-256 |

常规实验计划使用 `main_budget_eligible: false`。正式预训练阶段使用 `kind: formal_pretraining_phase_queue` 和对应的阶段、前驱与预算定义。两种计划各有一套校验和分派逻辑。[控制器实现](../../scripts/run_exclusive_gpu_queue.py) · [计划与恢复测试](../../tests/test_exclusive_gpu_queue.py)

## 接续现有队列

用原计划重启原控制器。它通过已记录的 PID 和进程启动时间识别仍在执行的任务。控制器版本可用 `sha256sum scripts/run_exclusive_gpu_queue.py` 和计划中的 `controller_sha256` 核对。

若计划来自仓库重构前，可以在单独目录检出[当时的控制器](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/scripts/run_exclusive_gpu_queue.py)。校验值与计划一致时，再从该目录运行同一份计划。

```bash
git worktree add --detach ../minifrontier-queue-previous 817afd7838dc163f8453bc822557fb661d07db17
cd ../minifrontier-queue-previous
sha256sum scripts/run_exclusive_gpu_queue.py
```
