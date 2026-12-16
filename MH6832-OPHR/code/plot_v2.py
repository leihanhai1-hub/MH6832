# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
ab = pd.read_csv(os.path.join(OUT, "ablation_v2.csv"))
fr = pd.read_csv(os.path.join(OUT, "freq_scan_v2.csv"))

# ---------- 图1：逐项修复瀑布 ----------
fig, ax = plt.subplots(figsize=(10, 5))
NAME_MAP = {"官方原样": "as-released", "全部修复": "all fixes"}
labels = []
for c in ab["case"]:
    if c in NAME_MAP:
        labels.append(NAME_MAP[c])
    else:
        labels.append(c.replace("+", "").replace("_", " "))
rets = (ab["total_return"] * 100).values
colors = ["#4C78A8" if v >= 0 else "#E45756" for v in rets]
bars = ax.bar(range(len(rets)), rets, color=colors, width=0.62, edgecolor="white")
for i, (b, v) in enumerate(zip(bars, rets)):
    ax.text(b.get_x() + b.get_width()/2, v + (0.25 if v >= 0 else -0.55),
            f"{v:+.2f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=10, fontweight="bold")
ax.axhline(0, color="black", lw=0.9)
# 瀑布连接线：前柱顶 -> 后柱顶，标出每步落差
for i in range(len(rets) - 1):
    x0, x1 = i + 0.31, i + 1 - 0.31
    ax.plot([x0, x1], [rets[i], rets[i]], color="grey", ls=":", lw=1.1, alpha=0.8)
    ax.plot([x1, x1], [rets[i], rets[i + 1]], color="grey", ls=":", lw=1.1, alpha=0.8)
    delta = rets[i + 1] - rets[i]
    if abs(delta) > 0.15:
        ax.annotate(f"{delta:+.2f}pp", xy=(x1, (rets[i] + rets[i + 1]) / 2),
                    xytext=(6, 0), textcoords="offset points",
                    fontsize=8, color="#666666", va="center")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
ax.set_ylabel("Total return over 91 days (%)")
ax.set_title("Cumulative effect of each fix (Oracle signal, 24h rebalance)", fontsize=12)
ax.grid(axis="y", alpha=0.25)
ax.set_ylim(min(rets) - 1.8, max(rets) + 1.6)
plt.tight_layout()
p1 = os.path.join(OUT, "fix_waterfall.png")
plt.savefig(p1, dpi=170); plt.close()
print("saved", p1)

# ---------- 图2：频率 x 费率 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
ax = axes[0]
styles = {"oracle": ("o", "#4C78A8"), "rule": ("s", "#F58518")}
for sig, (mk, col) in styles.items():
    d = fr[fr["signal"] == sig].sort_values("freq_h")
    ax.plot(d["freq_h"], d["sharpe_1x"], marker=mk, color=col, label=f"{sig} (1x fee)")
    ax.plot(d["freq_h"], d["sharpe_5x"], marker=mk, color=col, ls="--", alpha=0.75, label=f"{sig} (5x fee)")
ax.axhline(0, color="grey", lw=0.8, ls=":")
ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 6, 12, 24]); ax.set_xticklabels([1, 2, 3, 6, 12, 24])
ax.set_xlabel("rebalance interval (hours)"); ax.set_ylabel("Sharpe (annualised)")
ax.set_title("Sharpe vs rebalance frequency (post-fix)")
ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.25)

ax = axes[1]
w = 0.35
xs = np.arange(len([1, 2, 3, 6, 12, 24]))
for i, (sig, (mk, col)) in enumerate(styles.items()):
    d = fr[fr["signal"] == sig].sort_values("freq_h")
    ax.bar(xs + (i - 0.5) * w, d["turnover_usd"] / 1000, width=w, color=col, alpha=0.85, label=sig)
ax.set_xticks(xs); ax.set_xticklabels([1, 2, 3, 6, 12, 24])
ax.set_xlabel("rebalance interval (hours)"); ax.set_ylabel("perp notional turnover (k USD)")
ax.set_title("Turnover is the only cost channel that scales")
ax.legend(fontsize=8, frameon=False); ax.grid(axis="y", alpha=0.25)
plt.tight_layout()
p2 = os.path.join(OUT, "freq_scan_v2.png")
plt.savefig(p2, dpi=170); plt.close()
print("saved", p2)
