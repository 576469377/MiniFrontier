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


def difference_figure(single, triple):
    steps = sorted(single.keys() & triple.keys())
    delta = [1000 * (single[s] - triple[s]) for s in steps]
    fig = plt.figure(figsize=(5.7, 5.35), facecolor="white")
    ax = fig.add_axes((0.54, 0.055, 0.274, 0.694))
    ax.margins(x=0.1)
    ax.set_ylim(len(steps) - 0.35, -0.65)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, labelsize=15.5, colors=MUTED, pad=7)
    ax.yaxis.set_visible(False)
    ax.spines[:].set_visible(False)
    ax.xaxis.grid(color="#d7e0df", linewidth=0.7)
    ax.axvline(0, color=MUTED, linewidth=1.05)
    ax.set_axisbelow(True)

    title = "验证损失差 · 单圈减三圈"
    fig.text(0.038, 0.923, title, fontsize=21, color=INK, weight="bold")
    fig.text(0.304, 0.844, "NLL (nats/token)", ha="center", color=MUTED, fontsize=15.5)
    fig.text(0.754, 0.844, "差值 (10⁻³ nats/token)", ha="center", color=MUTED, fontsize=15.5)
    columns = [0.132, 0.31, 0.489, 0.97]
    for x, heading in zip(columns, ("步数", "单圈", "三圈", "差值"), strict=True):
        fig.text(x, 0.776, heading, ha="right", fontsize=16.5, color=INK)

    row_coords = matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData)
    for row, step in enumerate(steps):
        last_row = row == len(steps) - 1
        color = OCHRE if last_row else TEAL
        weight = "bold" if last_row else "regular"
        ax.scatter(
            delta[row],
            row,
            s=42 if last_row else 32,
            marker="D" if last_row else "o",
            color=color,
            gid=f"paired-step-{step}",
            zorder=3,
        )
        values = (
            f"{step:,}",
            f"{single[step]:.4f}",
            f"{triple[step]:.4f}",
            matplotlib.ticker.Formatter.fix_minus(f"{delta[row]:+.2f}"),
        )
        for x, value in zip(columns, values, strict=True):
            fig.text(
                x,
                row,
                value,
                transform=row_coords,
                ha="right",
                va="center",
                fontsize=17.2,
                color=color if x == columns[-1] else INK,
                weight=weight,
            )
    return (
        fig,
        title,
        (
            f"{len(steps)} 个共同检查点按训练步数排列。绝对损失单位为 nats/token。右栏将单圈减三圈的差值"
            f"放大一千倍。从第 {steps[0]} 步的 {delta[0]:+.2f} 变为第 {steps[-1]:,} 步的"
            f" {delta[-1]:+.2f}。正值表示三圈的损失较低。"
        ),
    )


def validation_figure(triple):
    steps = sorted(triple)
    first, last = steps[0], steps[-1]
    tail = steps[-4:]
    title = "三圈模型的验证损失"
    fig = plt.figure(figsize=(5.7, 5.65), facecolor="white")
    fig.text(0.038, 0.933, title, fontsize=21, color=INK, weight="bold")
    fig.text(0.038, 0.861, "全程", fontsize=17, color=INK)
    fig.text(0.17, 0.861, "NLL (nats/token)", fontsize=15.5, color=MUTED)
    fig.text(0.038, 0.407, "末段放大", fontsize=17, color=INK)
    fig.text(0.25, 0.407, f"第 {tail[0]:,} 至 {last:,} 步", fontsize=15.5, color=MUTED)

    overview = fig.add_axes((0.148, 0.575, 0.789, 0.232))
    detail = fig.add_axes((0.148, 0.148, 0.789, 0.217))
    detail.set_xlabel("训练步数", fontsize=16, color=MUTED, labelpad=4)
    for ax, series in ((overview, steps), (detail, tail)):
        # Keep measured endpoints on the x-axis. Skip nearby ticks before the final checkpoint.
        start, end = series[0], series[-1]
        ticks = [start]
        if start < end:
            if ax is overview:
                candidates = matplotlib.ticker.MaxNLocator(nbins=5, integer=True).tick_values(
                    start, end
                )
            else:
                candidates = [min(series, key=lambda s: abs(s - (start + end) / 2))]
            ticks.extend(
                t
                for t in candidates
                if start + 0.15 * (end - start) < t < end - 0.15 * (end - start)
            )
            ticks.append(end)
        ax.set_xticks(ticks, [f"{t:,.0f}" for t in ticks])
        ax.margins(x=0.035, y=0.13)
        ax.yaxis.set_major_locator(
            matplotlib.ticker.MaxNLocator(
                nbins=5 if ax is overview else 4, steps=[1, 2, 5, 10], min_n_ticks=3
            )
        )
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#809294")
        ax.spines[["bottom", "left"]].set_linewidth(0.7)
        ax.tick_params(length=3, width=0.7, pad=4, labelsize=15.5, colors=MUTED)
        ax.set_axisbelow(True)
        ax.axvspan(tail[0], last, color="#eaf3f1", zorder=0)
        ax.plot(
            series,
            [triple[s] for s in series],
            color=TEAL,
            linewidth=1.7,
            marker="o",
            markersize=4.2 if ax is overview else 5,
            gid="validation-history" if ax is overview else "validation-detail",
        )
    detail.scatter(last, triple[last], color=OCHRE, marker="D", s=40, zorder=4)
    for ax, step, offset, align, color in (
        (overview, first, (7, -1), "left", TEAL),
        (detail, tail[0], (8, 5), "left", TEAL),
        (detail, last, (-4, 18), "right", OCHRE),
    ):
        ax.annotate(
            f"{triple[step]:.4f}",
            (step, triple[step]),
            xytext=offset,
            textcoords="offset points",
            ha=align,
            fontsize=17.2,
            color=color,
            weight="bold",
        )
    return (
        fig,
        title,
        (
            f"上图展示全部 {len(steps)} 次三圈测量。固定留出集 NLL 从 {triple[first]:.4f} "
            f"变为 {triple[last]:.4f} nats/token。下图将第 {tail[0]:,} 至 {last:,} 步的"
            f"最后 {len(tail)} 个测点放大。纵轴单位相同。首点为 {triple[tail[0]]:.4f}。"
        ),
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
    # Keep labels selectable in the published SVG and editable in vector graphics tools.
    with plt.rc_context(
        {
            "font.family": ["Noto Sans CJK SC", "DejaVu Sans", "sans-serif"],
            "font.sans-serif": [
                "PingFang SC",
                "Microsoft YaHei",
                "DejaVu Sans",
            ],
            "svg.fonttype": "none",
            "svg.hashsalt": "minifrontier-validation",
        }
    ):
        fig, title, description = difference_figure(single, triple)
        save_curve(fig, folder / "loop-loss-difference.svg", title, description)
        fig, title, description = validation_figure(triple)
        save_curve(fig, folder / "validation-loss.svg", title, description)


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
