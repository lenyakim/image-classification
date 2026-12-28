"""Draw the README chart from results/accuracy.csv."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["CNN from scratch", "+ dropout, L2,\naugmentation", "ResNet-18,\ntransfer learning"]
SERIES = {"train_accuracy": ("Photos it trained on", "#a9cbf5"), "test_accuracy": ("New photos", "#1556a8")}

df = pd.read_csv(ROOT / "results/accuracy.csv")
df = df[df["task"] == "Sports balls"]

plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(7.2, 3.7), dpi=180)
x, w = np.arange(len(df)), 0.34
for i, (col, (label, color)) in enumerate(SERIES.items()):
    bars = ax.bar(x + (i - 0.5) * w, df[col] * 100, w - 0.02, color=color, label=label)
    ax.bar_label(bars, fmt="%.0f%%", padding=2, fontsize=9.5, color="#444444")
ax.set_xticks(x, NAMES)
ax.set_ylim(0, 108)
ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0, colors="#444444")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#bbbbbb")
ax.set_title("Share of sports balls named correctly", loc="left", fontsize=11.5, color="#191919", pad=28)
ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.99), ncol=2, frameon=False, fontsize=9.5,
          handlelength=1, handleheight=1, columnspacing=1.6)
fig.tight_layout()
out = ROOT / "docs/figures/overfitting.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, facecolor="white")
print(out)
