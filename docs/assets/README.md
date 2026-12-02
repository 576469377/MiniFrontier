# MiniFrontier 视觉素材

这里保存项目封面、图标和按本地配置绘制的架构图。模型结构见 [MF1.1](../models/minifrontier11.md)、[MF1.0](../models/minifrontier1.md) 与 [MiniDeepSeek-V4.1](../models/minideepseekv41.md)；原始报告图示见[上游素材](upstream/README.md)。

[返回文档导航](../README.md) · [项目首页](../../README.md)

## 模型架构图

| 图示 | 适合查看 |
|---|---|
| [minifrontier11-architecture.svg](minifrontier11-architecture.svg) | MF1.1 的 211M 结构：统一图文输入、16 层注意力、Single-Pass mHC、LatentMoE 与 lookup；无 MTP |
| [minideepseekv41-architecture.svg](minideepseekv41-architecture.svg) | V4.1 的 242M 文本配置：6+6 CED、CSA2 共享与读取、Single-Pass mHC、Engram |
| [minifrontier-architecture.svg](minifrontier-architecture.svg) | MF1.0 模块概览；参数与层序以[模型说明](../models/minifrontier1.md)为准 |
| [minifrontier1-detail.svg](minifrontier1-detail.svg) | MF1.0 的 228M 完整结构：输入汇合、16 层顺序、GR 子层读写、lookup 与 MTP |
| [minifrontier1-decoder.svg](minifrontier1-decoder.svg) | MF1.0 单层展开：GR 读写、残差旁路、潜在空间路由专家和全宽共享分支 |
| [minifrontier1-attention.svg](minifrontier1-attention.svg) | MF1.0 三种历史读取方式：KDA 递推、CSA 压缩 KV、QSA-MLA 原始 token 检索及缓存差异 |
| [miniinkling2-loop-path.png](miniinkling2-loop-path.png) | MiniInkling-2 教学版的四个物理层，以及单个 token 走过共享中间层的三圈路径 |

SVG 可直接下载并缩放。Kimi、Qwen、DeepSeek-V4 模型页以 Mermaid 展示本地配置，并附官方报告图作对照；MF1.0 的 MTP 数据流也有单独的 Mermaid 图。V4.1 图按文本配置绘制。

## 封面、标识与实验图片

首页沿用项目的折叠山峰意象，用 ImageGen 生成了蓝绿与金色的层叠纸面双峰。[主页封面](minifrontier-cover.webp)

九月的初版封面把项目名放在右侧。十一月的版本把文字移到左侧，保留了两道山峰。两张原图均可直接下载。[九月原图（PNG）](minifrontier-cover.png) · [十一月原图（WebP）](minifrontier-cover.webp)

[![九月的 MiniFrontier 封面，蓝金折纸山峰在左，项目名在右。](minifrontier-cover.png)](minifrontier-cover.png)

首页的三个导航图标也来自初版设计。[源码](icon-source.svg) · [实验](icon-experiment.svg) · [多模态](icon-multimodal.svg)

换图实验并排显示一对 224 × 224 的合成留出图片。MiniDeepSeek-V4.1 新数据分支在第 8,665 步对两图均回答「红色」。左图参考「黄色」，右图参考「红色」。两张图片在评测面板中的样本 ID 以 `cbf20f87`、`87762691` 开头。[换图示例原图](v41-image-swap-example.png) · [评分方法与结果](../guides/learning-path.md#看图时模型用了什么)

[项目标识](minifrontier-mark.svg)可用于引用。项目原创图示随仓库[许可证](../../LICENSE)发布，转载的报告图见[上游素材与来源](upstream/README.md)。
