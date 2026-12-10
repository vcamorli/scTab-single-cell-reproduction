import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

PROJECT = Path.cwd()

RESULTS = PROJECT / "results"

with open(RESULTS / "metrics.json") as f:
    metrics = json.load(f)

output = PROJECT / "figures"
output.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

labels = [
    "Published\nscTab",
    "Reproduced\nhierarchical",
    "Reproduced\nstrict"
]

values = [
    metrics["published_macro_f1"],
    metrics["reproduced_macro_f1"],
    metrics["uncorrected_macro_f1"]
]

colors = ["#64748B", "#2563EB", "#94A3B8"]

fig, ax = plt.subplots(figsize=(6.5, 4.5))

bars = ax.bar(
    labels,
    values,
    color=colors,
    width=0.58
)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.018,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontweight="bold"
    )

ax.set_ylim(0, 1.0)
ax.set_ylabel("Macro F1-score")
ax.set_title("Partial reproduction of scTab")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.yaxis.grid(
    True,
    linestyle="--",
    alpha=0.25
)

ax.set_axisbelow(True)

fig.text(
    0.5, 0.01,
    "Reproduction: 32,768 test cells; pretrained run 4.",
    ha="center",
    fontsize=9
)

fig.tight_layout(rect=[0, 0.06, 1, 1])

for extension in ["png", "pdf", "svg"]:
    fig.savefig(
        output / f"sctab_reproduction.{extension}",
        dpi=600,
        bbox_inches="tight"
    )

plt.close(fig)

print("FIGURE GENERATION COMPLETE")

for path in sorted(output.glob("sctab_reproduction.*")):
    print(path)
