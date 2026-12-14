# -*- coding: utf-8 -*-
"""方向一：对冲调仓频率 × 交易成本 扫描（P2 主实验）
输出：results/freq_scan.csv + results/freq_scan.png
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from harness import run_strategy, adjust_for_fee, metrics, END, START

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)

FREQS = [1, 2, 3, 6, 12, 24]
THRESH = 0.1
FEE_MULTS = [1, 2, 5, 10]

rows = []
raw = {}
for f in FREQS:
    t0 = time.time()
    r = run_strategy(signal="oracle", hedge_threshold=THRESH, hedge_every_h=f)
    m1 = metrics(r["net_value"])
    row = {"hedge_every_h": f, "n_hedge": r["n_hedge"], "steps": r["steps"],
           "turnover": round(float(r["turnover"][-1]), 1),
           "opt_fee": round(float(r["option_fee"][-1]), 6),
           "sharpe_1x": m1["sharpe"], "totret_1x": m1["total_return"], "mdd_1x": m1["mdd"]}
    for m in FEE_MULTS[1:]:
        mm = metrics(adjust_for_fee(r, m))
        row[f"sharpe_{m}x"] = mm["sharpe"]
        row[f"totret_{m}x"] = mm["total_return"]
    rows.append(row)
    raw[f] = r
    print(f"[freq {f}h] hedges={r['n_hedge']} turnover={row['turnover']:.0f} "
          f"sharpe1x={m1['sharpe']} t={time.time()-t0:.0f}s", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "freq_scan.csv"), index=False)
print(df.to_string())

# 图：频率 vs Sharpe（不同费率）
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m in FEE_MULTS:
        col = f"sharpe_{m}x" if m > 1 else "sharpe_1x"
        ax[0].plot(df["hedge_every_h"], df[col], marker="o", label=f"fee {m}x")
    ax[0].set_xlabel("hedge rebalance interval (hours)"); ax[0].set_ylabel("Sharpe")
    ax[0].set_title("Sharpe vs rebalance frequency"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[0].axvline(1, ls=":", c="gray")

    ax[1].bar(df["hedge_every_h"].astype(str), df["n_hedge"])
    ax[1].set_xlabel("hedge rebalance interval (hours)"); ax[1].set_ylabel("# hedges")
    ax[1].set_title("Number of hedge trades")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "freq_scan.png"), dpi=150)
    print("saved figure")
except Exception as e:
    print("plot skipped:", e)

# 保存净值曲线
try:
    nv = pd.DataFrame({f"h{f}": raw[f]["net_value"] for f in FREQS})
    nv.to_csv(os.path.join(OUT, "freq_scan_nav.csv"), index=False)
except Exception as e:
    print("nav save skipped:", e)
