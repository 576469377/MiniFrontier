"""Redraw archived validation measurements with Matplotlib.

The MiniInkling-2 figures use Noto Sans CJK SC. From the repository root, run
python -m scripts.plot_experiments docs/experiments/miniinkling2 --inkling.
"""

import argparse
import json
from pathlib import Path
from xml.dom import minidom

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#18343c"
TEAL = "#116b70"
OCHRE = "#99621d"
MUTED = "#52666b"


def training_axes(title, measurement, final_step):
    fig, ax = plt.subplots(figsize=(6.8, 3.95), facecolor="white")
    fig.subplots_adjust(left=0.136, right=0.946, top=0.72, bottom=0.21)
    fig.text(0.045, 0.875, title, color=INK, fontsize=23, weight="bold")
    fig.text(0.045, 0.765, measurement, color=MUTED, fontsize=16)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, labelsize=16, colors=MUTED)
    ax.yaxis.grid(color="#dce5e4", linewidth=0.75)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.02 * final_step, 1.02 * final_step)
    ticks = [0, 500, 1000, 1500, final_step]
    ax.set_xticks(ticks, [f"{step:,}" for step in ticks])
    ax.set_xlabel("训练步数", fontsize=16, color=MUTED, labelpad=5)
    return fig, ax


def label_point(ax, point, label, offset, align, color=TEAL):
    ax.annotate(
        label,
        point,
        xytext=offset,
        textcoords="offset points",
        ha=align,
        color=color,
        fontsize=15,
        weight="bold",
    )


def save_curve(fig, path, title, description):
    fig.savefig(path, metadata={"Date": None, "Title": title, "Description": description})
    plt.close(fig)
    with minidom.parse(str(path)) as svg:
        root = svg.getElementsByTagName("svg")[0]
        root.setAttribute("role", "img")
        root.setAttribute("aria-labelledby", "chart-title chart-description")
        root.setAttribute("xml:lang", "zh-CN")
        heading = root.getElementsByTagName("title")[0]
        heading.setAttribute("id", "chart-title")
        summary = svg.createElementNS(root.namespaceURI, "desc")
        summary.setAttribute("id", "chart-description")
        summary.appendChild(svg.createTextNode(description))
        root.insertBefore(summary, root.getElementsByTagName("metadata")[0])
        path.write_bytes(svg.toxml(encoding="utf-8"))


def plot_inkling(folder):
    runs = json.loads((folder / "loop-comparison.json").read_text())["runs"]
    single, triple = (
        {p["step"]: p["validation_nll"] for p in runs[k]["validation_history"]} for k in ("1", "3")
    )
    steps = sorted(single.keys() & triple.keys())
    delta = [single[step] - triple[step] for step in steps]
    last = steps[-1]

    # Embed glyphs so that the published SVGs also render on machines without a CJK font.
    with plt.rc_context(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans"],
            "svg.fonttype": "path",
            "svg.hashsalt": "minifrontier-validation",
        }
    ):
        title = "单圈与三圈的验证损失差"
        fig, ax = training_axes(title, "单圈 NLL 减三圈 NLL  ·  nats/token", last)
        ax.set_ylim(-0.0013, 0.0175)
        ax.set_yticks([0, 0.005, 0.010, 0.015], ["0", "0.005", "0.010", "0.015"])
        ax.axhline(0, color=MUTED, linewidth=1.1)
        ax.vlines(steps, 0, delta, color="#79a8a8", linewidth=2)
        ax.scatter(steps, delta, s=38, color=TEAL, zorder=3)
        ax.scatter(last, delta[-1], s=54, color=OCHRE, zorder=4)
        label_point(ax, (last, delta[-1]), f"{delta[-1]:+.5f}", (-2, 9), "right", OCHRE)
        save_curve(
            fig,
            folder / "loop-loss-difference.svg",
            title,
            f"验证损失差按单圈减三圈计算。单位为 nats/token。初始化时为 {delta[0]:.5f}。"
            f"第 {last:,} 步为 {delta[-1]:+.5f}。正值表示三圈模型的验证损失较低。",
        )

        steps = sorted(triple)
        first, last = steps[0], steps[-1]
        title = "三圈模型的验证损失"
        fig, ax = training_axes(title, "平均负对数似然  ·  nats/token", last)
        ax.set_ylim(4.35, 8.95)
        ax.set_yticks([5, 6, 7, 8])
        ax.plot(
            steps,
            [triple[step] for step in steps],
            color=TEAL,
            linewidth=2.3,
            marker="o",
            markersize=4.7,
        )
        label_point(ax, (first, triple[first]), f"{triple[first]:.4f}", (6, 4), "left")
        ax.scatter(last, triple[last], s=48, color=OCHRE, zorder=4)
        label_point(ax, (last, triple[last]), f"{triple[last]:.4f}", (-2, 10), "right", OCHRE)
        save_curve(
            fig,
            folder / "validation-loss.svg",
            title,
            f"三圈模型在固定的 4,064 个验证位置上评分。平均负对数似然从初始化的 {triple[first]:.4f} "
            f"降至第 {last:,} 步的 {triple[last]:.4f} nats/token。数值越低表示模型给留出文本的概率越高。",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument(
        "--inkling",
        action="store_true",
        help="read loop-comparison.json and draw the two MiniInkling-2 validation figures",
    )
    args = parser.parse_args()
    if args.inkling:
        plot_inkling(args.snapshot)
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for ax, model in zip(axes, ("minikimik3", "miniqwen4", "minideepseekv4"), strict=True):
        for path in sorted(args.snapshot.glob(f"strategy-recipe-pilots-v2--{model}*.json")):
            record = json.loads(path.read_text())
            points = [row for row in record["metrics"] if row["event"] == "validation"]
            ax.plot(
                [p["step"] for p in points],
                [p["lm_loss"] for p in points],
                marker=".",
                label=f"{record['run']['optimizer']} ({record['state']})",
            )
        ax.set(title=model, xlabel="Optimizer updates", ylabel="Validation LM NLL")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Recipe pilots: partial runs retained; compare within each model only")
    fig.savefig(args.snapshot / "validation.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
