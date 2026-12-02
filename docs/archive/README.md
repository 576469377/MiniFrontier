# 历史档案

这里保留过去实验的报告、原始计数、曲线和实现核查。文件里的步数、显存和 `running` 状态属于采集当天。近期实验与恢复点见[实验结果](../experiments.md)。

| 要复核什么 | 从哪里读 |
|---|---|
| 2026 年 9 月六个模型分别训到了哪里？ | [六模型训练快照](experiments/formal-progress-2026-09-15/README.md) · [各次实验索引](experiments/README.md) |
| 小模型为什么会背训练题、在新问题上重复？ | [固定检查点诊断](experiments/checkpoint-diagnostics-2026-09-14/README.md) · [早期训练复盘](legacy/training-failure-v1.md) |
| 更改注意力、专家计算或数据预取后，测到了什么？ | [实现与性能核查](audits/README.md) |
| 当时如何分配显卡？哪些检查点完成过清理？ | [设备调度与清理凭据](operations/README.md) |
| 怎样理解最早一版的接口与项目审查？ | [初版教育模型](legacy/training-educational-v1.md) · [三种来源模型的审查](legacy/project-review.md) |

旧路径 `docs/experiments/<运行名>/` 中的 9 月记录现在位于本目录的 `experiments/<运行名>/`，逐文件保留原名。旧 `docs/audits/`、`docs/legacy/` 及 `docs/operations/` 下的历史调度和清理记录分别归入 `audits/`、`legacy/` 和 `operations/`。原先散放在文档根目录的两篇报告现在是 [legacy/project-review.md](legacy/project-review.md) 和 [legacy/training-failure-v1.md](legacy/training-failure-v1.md)。历史 JSON 内的路径与源码校验值对应记录时的版本，可以按原提交查证。[整理前的文档树](https://github.com/576469377/MiniFrontier/tree/0223203755bb8e26764c0d51d6e38537475a2c75/docs)

部分训练器会校验研究方案的源文件。可执行训练方案单独保存在[原始策略及版本索引](../training-strategies/README.md)。训练权重、优化器状态和原始数据由运行机器保存。[本地产物保留规则](../operations/artifact-retention.md)
