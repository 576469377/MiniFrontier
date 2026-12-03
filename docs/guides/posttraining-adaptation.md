# 给 Kimi、Qwen 和 DeepSeek-V4 做后训练

预训练模型从前文预测下一个 token。要教它回答问题，先用带角色的对话做监督微调（SFT）。有判分规则的任务还可以让模型针对同一问题采样多份回答，按奖励或教师给出的概率更新参数。下面从一组可以在 CPU 上运行的算术任务开始。MF1.0 和 MF1.1 使用独立的[后训练接口](minifrontier1.md#后训练与草稿)。

## 在 CPU 上检查奖励

首先生成 256 道加减法题，再用程序为两份候选答案打分。输出目录选用新路径。

```bash
uv run minifrontier prepare-rl-data --output data/rl-arithmetic --count 256 --seed 42
uv run python - <<'PYCODE'
import json
from pathlib import Path
from minifrontier.training.rollouts import exact_reward

tasks = Path("data/rl-arithmetic/val.jsonl").read_text().splitlines()
task = json.loads(tasks[0])
print(task["prompt"])
for candidate in [task["answer"], str(int(task["answer"]) + 1)]:
    print(candidate, exact_reward(candidate, task["answer"]))
PYCODE
```

种子 42 生成 249 道训练题和 7 道验证题。第一道验证题是 885 + 410，回答 1295 得 1 分，1296 得 0 分。GRPO 对同一题采样多份回答，奖励有差异时才有组内学习信号。[文本示例](quickstart.md)里的 MiniQwen4 只做了八步 SFT，用它回答这批三位数算术题时，连续 32 个采样窗口都没有产生学习信号。实际训练应先用留出题检查起点模型能否偶尔答对。

## 写一条指令样本

```json
{
  "stage": "sft",
  "mode": "thinking",
  "effort": "high",
  "turns": [
    {"role": "user", "content": "2 加 3 是多少？"},
    {"role": "assistant", "reasoning": "从 2 再往后数三个数，得到 5。", "content": "5"}
  ]
}
```

`direct` 模式只写答案，`thinking` 模式分别写出推理和最终答案。编码器为推理强度、推理边界、最终答案和工具调用保留固定 token。损失覆盖助手的推理、输出格式、答案与 EOS。用户和系统消息、媒体、工具观察均作为上下文。编码清单用 `legacy`、`control-v1` 或 `mixed` 标明格式，正式 SFT 选用纯 `control-v1` 数据。权重中保存同一模板，推理时可显式传入 `--mode thinking --effort high`。[模板和控制 token](../../minifrontier/chat_controls.py)

## 给自己的任务定义奖励

将训练和验证任务分别写入 `train.jsonl`、`val.jsonl`，在同目录的 `manifest.json` 设置 `"chat_template": "control-v1"`，从使用相同模板的 SFT 权重开始训练。每道题指定领域、推理强度和判分方式。内置规则支持整数、文本、JSON、小函数测试、含单位与容差的数值，以及图像框坐标。[判分实现](../../minifrontier/training/verifiers.py)

下面是一项工具任务。助手需要把任务状态中的 `done` 写成布尔值 `true`，然后给出最终答案 `done`。判分器同时检查操作结果和回答。

```json
{
  "id": "finish-task-001",
  "prompt": "将状态 done 设为 true，然后回答 done。",
  "domain": "tools", "mode": "tool", "effort": "low",
  "environment": {
    "tools": ["set_value"], "state": {"done": false},
    "writable_keys": ["done"], "max_calls": 4
  },
  "verifier": {
    "kind": "tool_state", "state": {"done": true},
    "answer": {"kind": "exact_text", "answer": "done"}
  }
}
```

工具定义会加入上下文。助手发出工具调用后，执行器将观察作为新的消息交还给模型，多轮回答共用一个生成预算。任务可配置 `lookup`、`search`、`read_file`、`replace_text`、`set_value` 和隔离的 `python`。逐轮动作、工具结果和终止原因保存在轨迹中。[工具轨迹格式](../../minifrontier/training/tool_rollouts.py)

## 选择学习信号

| 路线 | 用什么更新学生 |
|---|---|
| GRPO | 在同一问题的多份回答间计算相对奖励，保留一份冻结的参考策略 |
| MiniKimi-K3 的 MOPD | 按领域和 effort 选择教师，用学生实际采样的 token 估计学习信号 |
| MiniDeepSeek-V4 的 OPD | 在学生生成的位置上读取教师的完整词表分布，计算反向 KL |

MOPD 和 OPD 用 `--teacher-map` 将领域和 effort 映射到本地教师权重。教师需与学生的模板、QAT 配方兼容，视觉任务还需要同一模型家族和视觉配置。媒体任务写入原图或原帧的引用与解码后的 RGB 哈希，同一问题的所有候选、参考和教师读入同一媒体。提示长度最多为 `--sequence-length` 减去 `--rollout-tokens`，`--rl-max-media-features` 默认是 64。

从自己的 SFT 权重训练时，`--init` 指向权重，`--data` 指向配套编码数据，`--rl-data` 指向任务目录，`--stage` 选择上表的算法（小写）。算术生成器使用旧模板，与它配套的 SFT 权重需采用相同格式。按实际生成量设预算时使用 `--response-tokens`。GRPO/MOPD 按有效回答平均，DeepSeek OPD 按有效回答位置平均。恢复时用 `--resume` 读取检查点，再用恢复的策略和随机状态采样。训练和验证轨迹按内容保存，长跑应为这部分数据留出磁盘空间。[采样与计量实现](../../minifrontier/training/rollouts.py) · [原生媒体的概率精度测量](https://github.com/576469377/MiniFrontier/blob/817afd7838dc163f8453bc822557fb661d07db17/docs/archive/audits/native-rollout-precision-v2.json)
