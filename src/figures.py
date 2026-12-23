from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def axes(title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)
    return fig, ax


def coverage_accuracy(results, path):
    c = pd.DataFrame(results["curve"])
    c = c[c.n_auto >= 10]  # fewer tenders than that make the line jump around
    q = results["queue"]
    fig, ax = axes("How accurate are the automatic answers?",
                   "Tenders categorised automatically (%)", "Of those, correct (%)")
    ax.axhline(90, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("90% target", (0, 90), xycoords=("axes fraction", "data"), xytext=(4, 4), textcoords="offset points", color=MUTED, fontsize=9)
    ax.plot(100 * c.coverage, 100 * c.accuracy, color=BLUE, linewidth=2)
    if q["n_auto"]:
        x, y = 100 * q["coverage"], 100 * q["accuracy"]
        low, high = (100 * v for v in q["accuracy_interval"])
        ax.plot([x, x], [low, high], color=BLUE, linewidth=1.5, alpha=0.5)
        ax.plot(x, y, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"chosen threshold\n{x:.0f}% automatic, {y:.0f}% correct", (x, low), xytext=(6, -4), textcoords="offset points", va="top", color=INK, fontsize=9)
    ax.set_xlim(0, 100)
    ax.margins(y=0.12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def learning_curve(results, path):
    d = pd.DataFrame(results["learning_curve"])
    fig, ax = axes("Test score by number of labelled tenders", "Training tenders", "Macro-F1")
    for color, (name, g) in zip((BLUE, ORANGE), d.groupby("model")):
        s = g.groupby("size").macro_f1.agg(["mean", "min", "max"])
        ax.fill_between(s.index, s["min"], s["max"], color=color, alpha=0.12, linewidth=0)
        ax.plot(s.index, s["mean"], color=color, linewidth=2, marker="o", markersize=6, markeredgecolor="white", label=name)
    ax.set_xlim(0)
    ax.legend(frameon=False, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def versions(second, choice, path):
    fig, ax = axes("How accurate are the automatic answers?", "Tenders sorted automatically (%)", "Of those, right (%)")
    ax.axhline(90, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("90% target", (0, 90), xycoords=("axes fraction", "data"), xytext=(4, 4), textcoords="offset points", color=MUTED, fontsize=9)
    for key, label, color in (("first", "First version", ORANGE), ("small", "Small model", AQUA), ("main", "Second version", BLUE)):
        c, q = pd.DataFrame(second["curve"][choice[key]]), second["queue"][choice[key]]
        c = c[c.n_checked >= 20]  # fewer labels than that make the line jump around
        x, y, ends = 100 * q["coverage"], 100 * q["accuracy"], [100 * v for v in q["interval"]]
        ax.plot(100 * c.coverage, 100 * c.accuracy, color=color, linewidth=2)
        ax.plot([x, x], ends, color=color, linewidth=1.5, alpha=0.5)
        ax.plot(x, y, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=2, label=f"{label}: {x:.0f}% sorted, {y:.0f}% right")
    ax.set_xlim(0, 100.5)
    ax.margins(y=0.12)
    ax.legend(frameon=False, labelcolor=INK, loc="lower left", title="At the chosen threshold", alignment="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw(results, folder=Path("reports/figures")):
    folder.mkdir(parents=True, exist_ok=True)
    coverage_accuracy(results, folder / "coverage_accuracy.png")
    if results["learning_curve"]:
        learning_curve(results, folder / "learning_curve.png")
