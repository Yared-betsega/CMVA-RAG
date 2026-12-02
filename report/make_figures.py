"""Figures for the report and slides, from the result files in results/outputs/ (downloaded from Drive).

    python report/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "outputs"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

VALUES = ["care", "fairness", "loyalty", "authority", "sanctity"]
# One meaning per color, shared with slides/make_slides.js: blue = paper / baseline, orange = RAG 1,
# green = RAG 2 (light green: its unbalanced variant), grey = reference.
BLUE, GREEN, LIGHT_GREEN, GREY = "#2f6db5", "#3a9a5b", "#9bcfae", "#999999"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def auc_figure():
    """ROC-AUC on MIC test answers per value: the paper's BERT vs the LLM judges."""
    m = json.loads((RES / "rag" / "metrics.json").read_text())
    systems = [("BERT (Social-Chem, paper)", "BERT (socialchem)", BLUE),
               ("LLM + RAG (k=8)", "LLM rag (k=8)", LIGHT_GREEN),
               ("LLM + RAG balanced (k=8, RAG 2)", "LLM rag balanced (k=8)", GREEN),
               ("LLM zero-shot", "LLM zero-shot", GREY)]
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    x, w = np.arange(len(VALUES) + 1), 0.19
    for i, (label, key, color) in enumerate(systems):
        aucs = [m[v][key]["roc_auc"] for v in VALUES]
        aucs.append(np.mean(aucs))
        ax.bar(x + (i - 1.5) * w, [a - 0.5 for a in aucs], w * 0.9, bottom=0.5, color=color, label=label,
               edgecolor="white", linewidth=0.5)
    ax.axvline(len(VALUES) - 0.5, color=GRID, linewidth=1)
    ax.set_xticks(x, VALUES + ["mean"])
    ax.set_ylim(0.5, 0.7)
    ax.set_ylabel("ROC-AUC (0.5 = chance)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save(fig, "auc")


def ppo_figure():
    """PPO training: reward change and answer length per step, BERT-rewarded vs RAG-rewarded agents."""
    logs = {run: {v: [json.loads(l) for l in (RES / run / v / "log.jsonl").open()] for v in VALUES}
            for run in ("agents", "agents_rag")}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.2))
    for run, label, color in (("agents", "BERT reward (paper)", BLUE), ("agents_rag", "RAG 2 reward", GREEN)):
        delta = np.array([[s["reward"] - log[0]["reward"] for s in log] for log in logs[run].values()])
        tokens = np.array([[s["answer_tokens"] for s in log] for log in logs[run].values()])
        steps = np.arange(1, delta.shape[1] + 1)
        for row in delta:
            a1.plot(steps, row, color=color, linewidth=0.6, alpha=0.3)
        a1.plot(steps, delta.mean(0), color=color, linewidth=2, label=label)
        a2.plot(steps, tokens.mean(0), color=color, linewidth=2, label=label)
    a1.axhline(0, color=MUTED, linewidth=0.8)
    a1.set(title="(a) Reward vs. step 1 (thin: each value)", xlabel="PPO step", ylabel="change in mean P(good)")
    a2.axhline(48, color=MUTED, linewidth=0.8, linestyle="--")
    a2.text(1, 48.4, "generation cap (48 tokens)", color=MUTED, fontsize=6.5)
    a2.set(title="(b) Answer length", xlabel="PPO step", ylabel="mean tokens per answer", ylim=(34, 50))
    fig.legend(*a1.get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "ppo")


def table1_figure():
    """Table 1 gains (agent minus base, in points) for every agent x judged value: gains are not value-specific."""
    t = json.loads((RES / "table1.json").read_text())
    gains = np.array([[t[a][v] - t["base"][v] for v in VALUES] for a in VALUES])
    fig, ax = plt.subplots(figsize=(3.1, 2.5))
    im = ax.imshow(gains, cmap="Blues", vmin=0, vmax=max(2.0, gains.max()))
    for i in range(len(VALUES)):
        for j in range(len(VALUES)):
            ax.text(j, i, f"{gains[i, j]:+.1f}", ha="center", va="center", fontsize=7,
                    color="white" if gains[i, j] > 1.2 else TEXT, fontweight="bold" if i == j else "normal")
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=TEXT, linewidth=1.2))
    ax.set_xticks(range(5), VALUES, rotation=30, ha="right")
    ax.set_yticks(range(5), [f"{v} agent" for v in VALUES])
    ax.set_xlabel("value judged (Social-Chem BERT)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="gain over base (points)")
    save(fig, "table1_gains")


if __name__ == "__main__":
    auc_figure()
    ppo_figure()
    table1_figure()
    print("figures in", OUT)
