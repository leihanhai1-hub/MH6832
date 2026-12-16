# -*- coding: utf-8 -*-
"""逐项修复的累积 ablation：从官方原样(全关)开始，逐个打开"""
import os, sys
import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
OUT = os.path.abspath(os.path.join(CODE, "..", "results"))

ORDER = ["iv_scale", "delta_unit", "perp_fee", "reversal", "rollover", "flat_perp"]
CASES = [("官方原样", [])]
acc = []
for k in ORDER:
    acc = acc + [k]
    CASES.append(("+" + k, list(acc)))
CASES.append(("全部修复", list(ORDER)))


def job(args):
    name, on = args
    import harness
    harness.set_fix(iv_scale=False, delta_unit=False, perp_fee=False, rule_signal=False,
                    reversal=False, rollover=False, flat_perp=False, perp_size=False)
    harness.set_fix(**{k: True for k in on})
    r = harness.run_strategy(signal="oracle", hedge_threshold=0.1, hedge_every_h=24)
    nv = np.asarray(r["net_value"], float)
    met = harness.metrics(nv)
    return {"case": name, "fixes_on": ",".join(on) if on else "-",
            "total_return": met["total_return"], "sharpe": met["sharpe"],
            "mdd": met["mdd"], "ann_vol": met["ann_vol"],
            "n_hedge": r["n_hedge"], "n_trade": r["n_opt_trade"],
            "dir_short": r["dir_count"].get(-1, 0),
            "dir_flat": r["dir_count"].get(0, 0),
            "dir_long": r["dir_count"].get(1, 0),
            "max_step": float(np.abs(np.diff(nv)).max())}


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(job, CASES))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "ablation_v2.csv"), index=False, encoding="utf-8-sig")
    print(df[["case", "fixes_on", "total_return", "sharpe", "max_step",
              "n_hedge", "dir_short", "dir_flat", "dir_long"]].to_string(index=False))
