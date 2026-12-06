"""
Turns experiments/results/summary.csv into the plots for the report.

    python experiments/plot_results.py
"""

import csv
from collections import defaultdict

import matplotlib.pyplot as plt

CSV_PATH = "experiments/results/summary.csv"
OUT_PATH = "experiments/results/udp_vs_tcp.png"

# rows[transport] = list of (loss_pct, row)
rows = defaultdict(list)
with open(CSV_PATH) as f:
    for row in csv.DictReader(f):
        rows[row["transport"]].append((float(row["loss_pct"]), row))

charts = [
    ("rtt_median_ms", "Median latency (ms)"),
    ("rtt_p95_ms", "95th percentile latency (ms)"),
    ("reply_rate", "Fraction of frames with a reply"),
]

fig, axes = plt.subplots(1, len(charts), figsize=(14, 4))
for ax, (column, title) in zip(axes, charts):
    for transport in ["udp", "tcp"]:
        points = sorted(rows[transport])
        losses = [loss for loss, _ in points]
        values = [float(row[column]) for _, row in points]
        ax.plot(losses, values, marker="o", label=transport.upper())
    ax.set_title(title)
    ax.set_xlabel("Packet loss (%)")
    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()
fig.savefig(OUT_PATH, dpi=150)
print(f"saved {OUT_PATH}")
