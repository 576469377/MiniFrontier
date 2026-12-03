# 上游报告图与出处

下列图片截自相应版本的技术报告。模型页将原图与本项目的缩比配置并列，便于核对模块的来源和层序。

| 本地图片 | 作者与报告 | 图号 / PDF 页码 | 使用位置 |
|---|---|---|---|
| [kimi-k3-architecture.png](kimi-k3-architecture.png) | Moonshot AI / Kimi Team，*Kimi K3: Open Frontier Intelligence*，[官方报告](https://github.com/MoonshotAI/Kimi-K3/blob/3cb39dfd32e51c3328e2e4b4af21341247d06c43/k3_tech_report.pdf#page=3) | Figure 2 / 第 3 页 | [MiniKimi-K3](../../models/minikimik3.md#官方报告结构图) |
| [qwen3.8-next-architecture.png](qwen3.8-next-architecture.png) | Qwen Team，*On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability*，[官方报告](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/69885871a64393807d988b27b1b5e380e8f28526/tech_report.pdf#page=2) | Figure 1 / 第 2 页 | [MiniQwen4](../../models/miniqwen4.md#官方报告结构图) |
| [deepseek-v4-architecture.png](deepseek-v4-architecture.png) | DeepSeek-AI，*DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*，[官方报告 v1](https://arxiv.org/pdf/2606.19348v1#page=6) | Figure 2 / 第 6 页 | [MiniDeepSeek-V4](../../models/minideepseekv4.md#官方报告结构图) |

## 提取与引用

[素材清单](manifest.json)记录原始 PDF 与裁剪图的 SHA-256、PDF 页码、缩放尺寸和裁剪坐标。复核时以 `pdftoppm -scale-to 3300` 栅格化整页，从左上角按像素坐标裁剪。PDF 页码从 1 开始。

报告插图的权利归原作者，引用时按表中报告的作者、图号与版本署名，并核对报告的使用条款。源代码与插图各有其许可。[第三方声明](../../../THIRD_PARTY_NOTICES.md) · [Kimi K3 仓库许可](https://github.com/MoonshotAI/Kimi-K3/blob/3cb39dfd32e51c3328e2e4b4af21341247d06c43/LICENSE) · [DeepSeek 报告发布记录](https://arxiv.org/abs/2606.19348v1)
