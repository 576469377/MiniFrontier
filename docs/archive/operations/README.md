# 设备调度与清理记录

2026 年 9 月，项目曾在共享显卡上比较训练配置，也清理过已结束实验的重复检查点。下面列出实验当时的条件与清理凭据。要管理自己的运行目录，请查阅[本地产物保留规则](../../operations/artifact-retention.md)。

| 运行记录 | 记录内容 |
|---|---|
| [共享显卡上的 MTP 对照](shared-gpu-experiments.md) | MTP 对照的资源分配、停止时间和当时的显存测量 |
| [MF1 机制实验](mf1-mechanism-experiments.md) · [MF1 语言诊断](mf1-language-performance.md) | 特定检查点、训练批量和并行占用条件 |
| [strategy-v2 调度](local-training.md) | 早期任务的机器、恢复点与预算 |

## 2026-09-09 清理

本次只清理原三个模型的 `educational-v1`、`acceptance-v1`、`acceptance-context` 和 `memorization-probe-v1` 中已完成阶段的 `checkpoint.pt`：共 31 份，释放约 85.16 GiB。

对应的 `model.pt`、tokenizer、配置、训练/验证日志及复盘材料保留；strategy-v2、MiniFrontier1.0 和运行中的实验不在该批清理范围内。

逐文件记录见 [清理清单](2026-09-09-legacy-checkpoint-cleanup.json)。

## 2026-09-10 清理与后续保留

另有 20 项已结束实验的优化器/RNG 检查点完成核对后回收，共 51.58 GiB；保留模型、tokenizer、最佳权重与报告。逐项结果见[回收凭据](../experiments/2026-09-10-pretraining-cutover/checkpoint-retirement.json)。该记录不改变上面 2026-09-09 清理的统计范围。

2026-09-11 另按依赖关系回收旧文本编码，约 8.23 GiB；原文、词表、manifest 与审计保留，见[编码缓存回收记录](../experiments/2026-09-10-pretraining-cutover/encoded-cache-retirement.json)。这部分是数据缓存，不计入上面的检查点回收量。

## 2026-09-12 编码归档

69 份旧 OCR、自然图像和诊断编码已归档。远端独立重读校验全部 1,292 个文件后，回收本地 996 个载荷文件，实际释放 **8.14 GiB**；保留元数据、tokenizer 和恢复清单。64 个活跃编码依赖保持完整，一份原始来源尚未核实的旧文档/图表编码继续保留。

归档完成时，编码缓存占 **14.79 GiB / 15 GiB**。新增编码需按届时占用重新核算余量。逐项计数与校验范围见[归档结果](../experiments/2026-09-10-pretraining-cutover/encoding-archive-2026-09-12.json)。

## 2026-09-13 检查点回收

清理 5 份旧来源模型恢复检查点、1 个废弃保存临时文件，以及 5 份已结束的 MF1 实验恢复检查点。MF1 先导出 float32 推理权重，每份 2,305 个张量与原检查点、CPU 加载结果一致；配置、tokenizer、step 和校验值一并保留在各运行的 `retained-inference/`。

共删除 **11 个文件**，扣除新增推理副本后净回收 **36.28 GiB**。当前四条正式训练、K1/D1/P0 阶段父检查点、Qwen 的恢复依赖及两份延期 instructions 恢复状态继续保留。历史 instructions 恢复读取自身完整检查点；其原 SFT 初始化文件退役后的限制见[逐文件清单](2026-09-13-checkpoint-cleanup.json)。原始日志、评估、数据和源码副本保留。

## 2026-09-14 检查点回收

删除上一轮执行升级的 4 份旧恢复副本，以及诊断目录中未被引用的 11 份 `.refresh` 残留，实际回收 **18.20 GiB**。其中 7 份残留只是硬链接别名，未计入释放空间；对应原文件仍在。

六条正式训练的当前检查点、K1/Q1/D1/P0 阶段终点、7 份本轮执行升级回退副本及延期 instructions 检查点保留。诊断控制器仍在使用的 13 份推理快照也保留。删除前逐项复核进程引用与文件身份，删除后确认六条训练由原进程继续更新。

旧执行升级的四个早期恢复点不再支持精确续训，后续完整检查点仍可使用。日志、指标、数据、tokenizer 和源码副本保持完整。逐文件结果与空间口径见[清理清单](2026-09-14-checkpoint-cleanup.json)。
