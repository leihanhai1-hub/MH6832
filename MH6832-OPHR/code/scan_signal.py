"""Run from MH6832_Group_Project with python MH6832/MH6832-OPHR/code/scan_signal.py."""
import argparse
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

MODES = ("oracle", "rule", "long", "short")
COLUMNS = ["config", "sharpe", "mdd", "total_return", "turnover", "n_hedge"]
PARAMS = dict(beta=0.1, hedge_threshold=0.1, hedge_every_h=24, lookback_h=24)


def setup(root):
    os.environ["OPHR_REPO"] = str(root / "OPHR_repo")
    sys.path.insert(0, str(root / "MH6832/MH6832-OPHR/code"))
    import harness as h
    if not all(h.FIX.values()) or h.RULE_RV_SOURCE != "self" or h.PERP_FEE_RATE != 0.0005:
        raise RuntimeError("Check the shared harness settings before comparing strategies.")
    return h


def run(job):
    root, mode = job
    h = setup(root)
    factory = h.make_signal_fn
    policy = h.OraclePolicy(beta=0.1, lookforward_window=24, delta_threshold=0.1)
    observations = []

    def capture(*args, **kwargs):
        decide = factory(*args, **kwargs)

        def observe(state, info, hist_rv):
            signal = decide(state, info, hist_rv)
            # Evaluate the decision only after the shared strategy has made it.
            future = policy.calculate_future_rv(state, info)
            iv = h._align_iv(policy.get_current_iv(state))
            if not np.isfinite([future, iv]).all() or iv <= 0:
                raise ValueError("Invalid RV or IV")
            observations.append((state["timestamp"], signal, np.sign(future - iv)))
            return signal

        return observe

    h.make_signal_fn = capture
    try:
        r = h.run_strategy(signal=mode, **PARAMS)
    finally:
        h.make_signal_fn = factory
    decisions = pd.DataFrame(observations, columns=["time", "signal", "target"])
    nav = pd.Series(r["net_value"], index=pd.DatetimeIndex(r["timestamps"]), name=mode)
    if not (pd.DatetimeIndex(decisions.time) + pd.Timedelta(hours=1)).equals(nav.index):
        raise ValueError("Decision and NAV timestamps are misaligned")
    active = decisions[decisions.signal != 0]
    if active.empty:
        raise ValueError(f"No active signals for {mode}")
    hits = int(active.signal.eq(active.target).sum())
    m = h.metrics(nav.to_numpy())
    row = [mode, m["sharpe"], m["mdd"], m["total_return"], r["turnover"][-1], r["n_hedge"]]
    print(f"Completed {mode}", flush=True)
    return row, nav, hits, len(active)


def analyze(root, runs):
    h = setup(root)
    nav = pd.concat([run[1] for run in runs], axis=1)
    if not np.isfinite(nav.to_numpy()).all() or not (nav.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("Strategies must share one complete hourly window")
    summary = pd.DataFrame([run[0] for run in runs], columns=COLUMNS)
    sampled = nav.iloc[::24]
    daily = sampled.pct_change(fill_method=None).dropna()

    def sharpe(returns):
        # Give the shared hourly sampler exactly one point per supplied daily NAV.
        path = np.r_[1., np.cumprod(1 + np.asarray(returns))]
        return h.metrics(np.repeat(path, 24))["sharpe"]

    for row in summary.itertuples():
        if not np.isclose(sharpe(daily[row.config]), row.sharpe):
            raise ValueError("Daily sampling does not match harness.metrics")

    accuracy = pd.DataFrame([
        dict(config=row[0], correct=hits, n_active=count, directional_accuracy=hits/count)
        for row, _, hits, count in runs
    ])

    rng = np.random.default_rng(6832)
    o, r = daily.oracle.to_numpy(), daily.rule.to_numpy()
    draws = []
    for _ in range(1000):
        ix = rng.integers(0, len(o), size=len(o))
        draws.append(sharpe(o[ix]) - sharpe(r[ix]))
    lo, hi = np.quantile(draws, [.025, .975])
    gap = round(sharpe(o)-sharpe(r), 4)
    bootstrap = pd.DataFrame([dict(config="oracle_minus_rule", paired_days=len(o),
        replicates=len(draws), seed=6832, point_difference=gap,
        ci95_low=round(lo, 8), ci95_high=round(hi, 8))])

    ticker = pd.read_parquet(root/"OPHR_repo/sample_data/BTC/volticker.parquet",
                             columns=["timestamp", "1d_current"])
    ticker.timestamp = pd.to_datetime(ticker.timestamp)
    iv = ticker.set_index("timestamp")["1d_current"].reindex(sampled.index[:-1]).to_numpy(float)
    if not np.isfinite(iv).all():
        raise ValueError("Missing opening IV")
    a, b = np.quantile(iv, [1/3, 2/3])
    groups = [iv <= a, (iv > a) & (iv <= b), iv > b]
    if any(mask.sum() < 2 for mask in groups):
        raise ValueError("Too few days in an IV group")
    regimes = pd.DataFrame([
        dict(config=mode, regime=name, n_days=int(mask.sum()),
             sharpe=sharpe(daily.loc[mask, mode]), iv_q33=a, iv_q67=b)
        for name, mask in zip(("low", "medium", "high"), groups) for mode in MODES
    ])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for mode, color in zip(MODES, ["#00758d", "#c84a22", "#7963ae", "#217646"]):
        ax.plot(nav.index, nav[mode]/10, label=mode.title(), color=color, lw=1.7)
    ax.axhline(1, ls="--", color="gray", lw=.9)
    ax.set(title="BTC volatility strategies | 24-hour hedge checks", ylabel="NAV / initial capital")
    ax.legend(ncol=4)
    ax.grid(alpha=.18)
    out = root / "MH6832/MH6832-OPHR/results"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/"signal_comparison.png", dpi=180)
    plt.close(fig)
    summary.to_csv(out/"signal_scan.csv", index=False)
    accuracy.to_csv(out/"signal_accuracy.csv", index=False)
    bootstrap.to_csv(out/"signal_bootstrap.csv", index=False)
    regimes.to_csv(out/"signal_regime.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.hist(draws, bins=35, color="#17788a", edgecolor="white", linewidth=.6)
    ax.axvspan(lo, hi, color="#17788a", alpha=.07)
    ax.axvline(0, color="#283447", ls="--", lw=1.6, label="Zero")
    ax.axvline(gap, color="#794597", lw=2, label=f"Observed gap  {gap:.4f}")
    # The lower bound and zero nearly coincide at this scale.
    ax.axvline(lo, color="#cb511b", lw=1.2, zorder=1.9,
               label=f"95% interval  [{lo:.5f}, {hi:.6f}]")
    ax.axvline(hi, color="#cb511b", lw=1.2)
    ax.set(title="Oracle minus Rule Sharpe | 1,000 paired daily bootstrap draws",
           xlabel="Sharpe difference", ylabel="Number of draws")
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(out/"signal_bootstrap.png", dpi=180)
    plt.close(fig)
    print(summary.to_string(index=False), out, sep=chr(10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    root = args.project_root.resolve()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(run, [(root, mode) for mode in MODES]))
    analyze(root, runs)


if __name__ == "__main__":
    main()
