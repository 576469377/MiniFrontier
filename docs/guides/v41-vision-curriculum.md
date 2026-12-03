# MiniDeepSeek-V4.1 的三阶段视觉训练

这条课程把视觉编码器从图文匹配一路训到语言生成。三阶段之间只传递视觉塔。临时解码器完成它的任务后就可以释放，正式语言主干和投影各自重新初始化。

| 阶段 | 训练任务 | 交给下阶段的权重 |
|---|---|---|
| V-C 图文对比 | 4 层、宽度 192 的 ViT 处理最长边 224 像素的等比图像。每批 32 张图，用 SigLIP 损失匹配描述，4,000 步共 128,000 对曝光。文本侧对前 96 个 BPE token 的词向量取均值，相同截断文本可对应多张正例图。 | `V-C/tower.pt` 内含 35 个 ViT 张量。文本词向量和两个对比投影到此结束。 |
| V-AR 视觉描述 | 将塔接到随机初始化的约 35.46M 参数临时 MoE 解码器，以 8M 个受监督位置预测描述与答案。描述、OCR、图表、视觉问答的抽样权重为 45%、25%、15%、15%，每张图最多 64 个视觉特征。 | `generative-vit.pt` 内含 1,887,360 个视觉参数。 |
| 图文联合预训练 | 正式主干宽度 512、12 层，使用 2,048 上下文。目标为 2.5B 个受监督位置与 1M 次图像曝光。前 1.55B 冻结塔主体，归一化末层和投影继续训练。 | 同一条训练跨过解冻点，ViT 以主干十分之一的学习率更新，主干的优化器状态和样本游标延续。 |

原版 DeepSeek-V4.1 先在约 470 亿个图文配对上做对比学习，接入临时 4B MoE 后再用约 2,360 亿 token 学图像描述等任务。正式主干训练 45 万亿 token，约在 28 万亿时解冻视觉塔。此处的小配置保留训练顺序、2D RoPE 视觉塔、3×3 合并投影与分段解冻，选用本地语料、轻量文本编码器及较小分辨率。缩比模型的 CE 预算只计有目标标签的位置。[原报告 §2.5、§4.2.2](https://arxiv.org/pdf/2609.19969) · [官方视觉实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/dba1be0a40aa45a94ad051997016db3960a90277/inference/vision.py)

## 在同一张 GPU 上运行

在仓库根目录运行 `uv sync --locked --extra training --extra monitoring`。V-C 会将检索指标写进 TensorBoard。下方命令用 `--no-sync` 沿用该环境，自动衔接与恢复都使用同一个 Python 解释器。将下列变量设置为本机路径。两个训练库各含 `manifest.json` 和 `media-mixture.json`，图文对从已经编码的单图组件中提取。

| 变量 | 内容 |
|---|---|
| `NATIVE_COMPONENT`、`MEDIA_ROOT` | 含英文描述的原生图像组件、对应的原始图片目录 |
| `VISUAL`、`MIXED` | V-AR 使用的纯视觉库、主干使用的图文混合库 |
| `PAIRS`、`RUN`、`PLAN_DIR` | 新的图文对目录、各阶段运行目录、保存衔接计划的目录 |

```bash
uv run --no-sync python -m scripts.prepare_v41_caption_pairs --source "$NATIVE_COMPONENT" \
  --media-root "$MEDIA_ROOT" --output "$PAIRS"
```

生成本机计划并启动 V-C。计划固定输入清单、抽样配比、模型配置和各阶段命令。V-C 完成后释放 GPU，并在原设备上继续 V-AR 和主干训练。动态解冻使用单设备。

```bash
uv run --no-sync python -m scripts.prepare_v41_continuation --pairs "$PAIRS" --visual "$VISUAL" \
  --mixed "$MIXED" --run "$RUN" --output "$PLAN_DIR/continuation.json"
uv run --no-sync python -m scripts.v41_vision_curriculum contrastive --data "$PAIRS" \
  --config configs/strategies/minideepseekv41-vision-main.json --output "$RUN/V-C" \
  --eval-limit 103 --next-plan "$PLAN_DIR/continuation.json"
```

若 V-C 本身中断，在原命令加 `--resume` 恢复对比学习。若 V-AR 或主干中断，等原进程退出后，用相同的设备和计划运行以下命令。控制器将从最近的完整检查点接续。

```bash
uv run --no-sync python -m scripts.run_v41_visual_stages --plan "$PLAN_DIR/continuation.json" \
  --contrastive-output "$RUN/V-C"
```

<details>
<summary>逐阶段手动运行</summary>

使用前面生成的图文对。以下命令展开同一条路线，可以在每次迁移后检查塔和解码器分别来自哪里。续训 V-AR 或主干时，将其 `--init` 换为 `--resume path/to/checkpoint.pt`。

```bash
uv run --no-sync python -m scripts.v41_vision_curriculum contrastive --data "$PAIRS" \
  --config configs/strategies/minideepseekv41-vision-main.json --output "$RUN/V-C" \
  --steps 4000 --batch-size 32 --side 224 --text-length 96 --eval-limit 103
uv run --no-sync python -m scripts.v41_vision_curriculum attach --role temporary --tower "$RUN/V-C/tower.pt" \
  --config configs/strategies/minideepseekv41-vision-temporary.json \
  --tokenizer "$PAIRS/tokenizer.json" --output "$RUN/temporary-init.pt"
uv run --no-sync python -m minifrontier.training.train --model minideepseekv41 --stage pretrain \
  --data "$VISUAL" --media-mixture "$VISUAL/media-mixture.json" --ce-tokens 8000000 \
  --sequence-length 2048 --batch-size 2 --grad-accum 4 --seed 42 --max-data-epochs 1 \
  --optimizer v41_muon_sinkhorn --save-every 200 --eval-every 1000 --eval-batches 8 --log-every 5 \
  --init "$RUN/temporary-init.pt" --output "$RUN/V-AR"
uv run --no-sync python -m scripts.v41_vision_curriculum extract --checkpoint "$RUN/V-AR/model.pt" \
  --output "$RUN/generative-vit.pt"
uv run --no-sync python -m scripts.v41_vision_curriculum attach --role main --tower "$RUN/generative-vit.pt" \
  --config configs/strategies/minideepseekv41-vision-main.json --seed 20261111 \
  --tokenizer "$PAIRS/tokenizer.json" --output "$RUN/main-init.pt"
uv run --no-sync python -m minifrontier.training.train --model minideepseekv41 --stage pretrain \
  --data "$MIXED" --media-mixture "$MIXED/media-mixture.json" --ce-tokens 2500000000 \
  --sequence-length 2048 --batch-size 2 --grad-accum 4 --seed 42 --max-data-epochs 6 \
  --optimizer v41_muon_sinkhorn --save-every 200 --eval-every 1000 --eval-batches 8 --log-every 5 \
  --schedule wsd --v41-thaw-ce 1550000000 --vision-lr 3e-5 --lr 3e-4 --projector-lr 3e-4 \
  --init "$RUN/main-init.pt" --output "$RUN/joint"
```

</details>

## 如何读留出结果

V-C 从固定版本的 ALLaVA-LAION 英文描述中取得 21,409 张训练图、103 张验证图和 199 张测试图，按组和解码后的 RGB 内容隔离。训练约曝光 5.98 遍。描述长度中位数为 197 个 BPE token，多数训练图只用到了描述的前半段。[语料与读取方式](data-sources.md)

在 199 对留出图文中，图找文第一名正确数从同种子随机塔的 1 对增至 24 对，文找图从 0 对增至 27 对。这是 4,000 步终点的检索结果。测试接入语言主干后的视觉能力，还需从图中生成短答、做 OCR 或换图对照。

V-AR 的确定性采样回放包含 63,432 次图像曝光、8,000,460 个 CE 标签。主干第一个更新含 6 条文本、2 条图像样本。回放用于检查混合数据的采样顺序和预算，完成了多少训练应读运行目录中的 token 账本。[阶段计划生成器](../../scripts/prepare_v41_continuation.py) · [检查点与进度](../operations/experiment-management.md)
