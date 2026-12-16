# -*- coding: utf-8 -*-
"""方向一 v2：修复后 频率 x 成本 扫描（oracle 上界 + rule 可实现）"""
import os, sys, json
import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
OUT = os.path.abspath(os.path.join(CODE, "..", "results"))
os.makedirs(OUT, exist_ok=True)

FREQS = [1, 2, 3, 6, 12, 24]
SIGNALS = ["oracle", "rule"]
FEE_MULTS = [1, 2, 5, 10]
THRESH = 0.1


def job(args):
    signal, freq = args
    import harness
    r = harness.run_strategy(signal=signal, hedge_threshold=THRESH, hedge_every_h=freq)
    nv = np.asarray(r["net_value"], float)
    row = {"signal": signal, "freq_h": freq, "thr": THRESH,
           "n_hedge": r["n_hedge"], "n_trade": r["n_opt_trade"],
           "turnover_usd": float(r["turnover"][-1]),
           "opt_fee": float(r["option_fee"][-1]),
           "perp_fee": float(r["perp_fee"][-1]),
           "dir_long": r["dir_count"].get(1, 0),
           "dir_flat": r["dir_count"].get(0, 0),
           "dir_short": r["dir_count"].get(-1, 0)}
    for m in FEE_MULTS:
        r2 = harness.adjust_for_fee(r, m)
        met = harness.metrics(r2)
        row[f"sharpe_{m}x"] = met["sharpe"]
        if m == 1:
            row.update({"total_return": met["total_return"], "mdd": met["mdd"],
                        "calmar": met["calmar"], "ann_vol": met["ann_vol"]})
    return row


if __name__ == "__main__":
    import time
    from concurrent.futures import ProcessPoolExecutor
    tasks = [(s, f) for s in SIGNALS for f in FREQS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(job, tasks))
    rows.sort(key=lambda r: (r["signal"], r["freq_h"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "freq_scan_v2.csv"), index=False, encoding="utf-8-sig")
    print("elapsed %.1fs" % (time.time() - t0))
    cols = ["signal", "freq_h", "sharpe_1x", "sharpe_5x", "total_return", "mdd", "n_hedge", "turnover_usd"]
    print(df[cols].to_string(index=False))
