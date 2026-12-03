# 架构图与项目素材

## 模型架构图

| 图示 | 适合查看 |
|---|---|
| [MF1.1 主干](mf11-decoder.svg) · [子层残差更新](mf11-residual-update.svg) | 从一个解码层展开路由专家与压缩注意力，结合系数矩阵读出第 2 路残差如何写回 |
| [minifrontier11-architecture.svg](minifrontier11-architecture.svg) | MF1.1 的 211M 结构：统一图文输入、16 层注意力、Single-Pass mHC、LatentMoE 与 lookup；无 MTP |
| [minideepseekv41-architecture.svg](minideepseekv41-architecture.svg) | V4.1 的 242M 文本配置：6+6 CED、CSA2 共享与读取、Single-Pass mHC、Engram |
| [minifrontier-architecture.svg](minifrontier-architecture.svg) | MF1.0 模块概览；参数与层序以[模型说明](../models/minifrontier1.md)为准 |
| [minifrontier1-detail.svg](minifrontier1-detail.svg) | MF1.0 的 228M 完整结构：输入汇合、16 层顺序、GR 子层读写、lookup 与 MTP |
| [minifrontier1-decoder.svg](minifrontier1-decoder.svg) | MF1.0 单层展开：GR 读写、残差旁路、潜在空间路由专家和全宽共享分支 |
| [minifrontier1-attention.svg](minifrontier1-attention.svg) | MF1.0 三种历史读取方式：KDA 递推、CSA 压缩 KV、QSA-MLA 原始 token 检索及缓存差异 |
| [MiniInkling-2 主干](miniinkling2-architecture.svg) · [层调用次序](miniinkling2-loop.svg) · [消息读取](miniinkling2-message.svg) | 按四行权重读取八次调用，展开第 4 次调用，从读取权重矩阵追踪 Q 消息的门控与投影。[原始层序插图](miniinkling2-loop-path.png) |

SVG 原图可放大查看单层计算与张量路径。Kimi、Qwen 和 DeepSeek-V4 的模型页也附有上游报告图，出处、图号和使用条款见[报告图索引](upstream/README.md)。

## 实验插图

[循环深度实验](../experiments/miniinkling2-training.md)有两张可以放大的训练图：[十个共同测点的损失差](../experiments/miniinkling2/loop-loss-difference.svg)与[三圈模型的验证曲线](../experiments/miniinkling2/validation-loss.svg)。

- [换图实验](v41-image-swap-example.png)展示问题相同、颜色不同的两张留出图片。第 8,665 步的 V4.1 检查点对两张图都回答「红色」。[评测方法与对照结果](../guides/learning-path.md#看图时模型用了什么)
- [检查点工作台](checkpoint-workbench.webp)展示两个教学模型对同一提示的实际续写。两者均训练 2,048 步，使用相同解码设置。[操作步骤](../guides/demo-experiments.md)

## 项目标识

蓝绿与金色的折纸双峰是 MiniFrontier 的项目标识。首页采用文字在左侧的 WebP 封面，下图为文字在右侧的早期 PNG 版本。两版均保留了原始图像。

[![MiniFrontier 早期封面，蓝金色折纸山峰位于左侧。](minifrontier-cover.png)](minifrontier-cover.png)

[首页封面](minifrontier-cover.webp) · [方形标识](minifrontier-mark.svg) · [源码图标](icon-source.svg) · [实验图标](icon-experiment.svg) · [多模态图标](icon-multimodal.svg) · [项目许可证](../../LICENSE)
