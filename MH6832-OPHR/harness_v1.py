# -*- coding: utf-8 -*-
"""
共享回测 harness（项目口径唯一来源）
- 不依赖 torch，只用 env + 规则对冲器
- 输出：逐小时净值、累计期权费、累计对冲费、对冲次数、成交笔数
- 费用线性可加：不同费率倍数由同一轨迹外推（见 adjust_for_fee）

用法：
    from harness import run_strategy
    r = run_strategy(signal="oracle", hedge_threshold=0.1, hedge_every_h=1)
"""
import os, sys, datetime
from decimal import Decimal
from typing import Optional

REPO = os.environ.get("OPHR_REPO", r"C:\Users\harry\Desktop\OPHR_repo")
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)
assert os.path.exists(os.path.join(REPO, "env")), (
    f"找不到 OPHR 官方代码：{REPO}。请先把官方仓库克隆到本地，"
    "并设置环境变量 OPHR_REPO 指向它，例如 "
    r'setx OPHR_REPO "C:\path\to\OPHR_repo"'
)

import yaml
import numpy as np
import env.config as ecfg
from env.data.data_handler import DataHandler
from env.base_env import BaseEnv
from env.rl_env import RLEnv
from env.base.action import OptionAction, HedgeAction
from hedgers.delta_hedger import DeltaThresholdHedger
from oracle.oracle_policy import OraclePolicy

START = datetime.datetime(2024, 1, 2)
# 数据到 2024-03-31 23:00；BaseEnv 的 end_time 会被手动改到最后一小时
END = datetime.datetime(2024, 3, 31, 23, 0)

_CFG_ENV = yaml.safe_load(open(os.path.join(REPO, "configs/env_config.yaml"), encoding="utf-8"))
_PM = {k: {kk: Decimal(str(vv)) for kk, vv in v.items()} for k, v in _CFG_ENV["pm_config"].items()}
_ORIG_FEE = dict(ecfg.fee_config["BTC_ETH_Options"])


# ---------- 工具：选 ATM 跨式 ----------
def select_atm_straddle(options_chain: dict, underlying_price) -> tuple:
    if not options_chain:
        return None, None
    up = float(underlying_price)
    best_strike, expiry, min_diff = None, None, float("inf")
    for sym, opt in options_chain.items():
        d = abs(float(opt.strike_price) - up)
        if d < min_diff:
            min_diff, best_strike, expiry = d, opt.strike_price, opt.expiration
    if best_strike is None:
        return None, None
    call_sym = put_sym = None
    for sym, opt in options_chain.items():
        if opt.strike_price == best_strike and opt.expiration == expiry:
            if "-C" in sym:
                call_sym = sym
            elif "-P" in sym:
                put_sym = sym
    return call_sym, put_sym


def build_option_action(state, position, direction) -> OptionAction:
    ts = state["timestamp"]
    act = OptionAction(timestamp=ts, trades={})
    if direction in (1, -1):
        if len(position.option_positions) == 0:
            chain = state.get("options_chain", {})
            if chain:
                first = next(iter(chain.values()))
                c, p = select_atm_straddle(chain, first.underlying_price)
                if c and p:
                    q = Decimal("1") if direction == 1 else Decimal("-1")
                    act.trades[c] = q
                    act.trades[p] = q
    else:
        for sym, pos in position.option_positions.items():
            if pos.net_quantity != 0:
                act.trades[sym] = -pos.net_quantity
    return act


def build_hedge_action(state, hedger) -> HedgeAction:
    g = state["greeks"]
    delta, gamma, theta, vega = g[0], g[1], g[2], g[3]
    market_info = {}
    chain = state.get("options_chain", {})
    if chain:
        market_info["mark_price"] = next(iter(chain.values())).underlying_price
    qty = hedger.compute_hedge(delta, gamma, theta, vega, position_info={}, market_info=market_info)
    return HedgeAction(timestamp=state["timestamp"], quantity=qty)


# ---------- 信号 ----------
def make_signal_fn(mode: str, beta: float = 0.1, lookback_h: int = 24, lower: float = 0.0):
    """mode: 'oracle'（含未来 RV，不可实现上界）/ 'rule'（只用过去 RV）/ 'long'（恒多 vol）/ 'short'（恒空 vol）
    rule: 用过去 lookback_h 小时的已实现波动率与当前 ATM IV 比较，无需 future_info。
    """
    oracle = OraclePolicy(beta=beta, lookforward_window=168, delta_threshold=0.1)

    def fn(state, info, hist_rv):
        if mode == "oracle":
            return oracle.generate_signal(state, info)
        if mode == "long":
            return 1
        if mode == "short":
            return -1
        if mode == "rule":
            iv = oracle.get_current_iv(state)
            if hist_rv is None or iv is None or iv <= 0:
                return 0
            if hist_rv >= iv * (1 + beta):
                return 1
            if hist_rv <= iv * (1 - beta):
                return -1
            return 0
        raise ValueError(mode)

    return fn


# ---------- 主回测 ----------
def run_strategy(signal: str = "oracle", hedge_threshold: float = 0.1, hedge_every_h: int = 1,
                 start: datetime.datetime = START, end: datetime.datetime = END,
                 beta: float = 0.1, lookback_h: int = 24, verbose: bool = False) -> dict:
    dh = DataHandler(
        start_date=start, end_date=end, crypto="BTC",
        options_chain_path="sample_data/BTC/option_chain",
        perpetual_data_path="sample_data/BTC/perp.parquet",
        volatility_ticker_path="sample_data/BTC/volticker.parquet",
    )
    base = BaseEnv(dh, {"episode_length": 1, "option_interval": 60, "hedge_interval": 60,
                        "include_volatility_tickers": True}, crypto="BTC", pm_config=_PM)
    env = RLEnv(base)
    state, info = env.reset(start, end)
    base._end_time = end  # 覆盖到最后一小时

    sig_fn = make_signal_fn(signal, beta=beta, lookback_h=lookback_h)
    hedger = DeltaThresholdHedger(delta_threshold=hedge_threshold, hedge_ratio=1.0)

    # 过去 RV 的滚动缓存（rule 信号用；用 perp 的 log_return 特征累加）
    rv_win = []

    ts_list, nv_list = [], []
    opt_fee_hist, hdg_fee_hist = [], []
    turnover_hist = []          # 累计对冲名义额（USDT），用于费率标准化
    cum_turnover = 0.0
    n_hedge, n_opt_trade = 0, 0
    done = False
    step_i = 0
    last_year = None
    while not done:
        hist_rv = float(np.std(rv_win) * np.sqrt(24 * 365)) if len(rv_win) >= lookback_h else None

        direction = sig_fn(state, info, hist_rv)
        opt_act = build_option_action(state, info["position"], direction)

        # 对冲：每 hedge_every_h 小时调一次
        if step_i % max(1, hedge_every_h) == 0:
            hdg_act = build_hedge_action(state, hedger)
            if hdg_act.quantity:
                n_hedge += 1
                cum_turnover += abs(float(hdg_act.quantity))
        else:
            hdg_act = HedgeAction(timestamp=state["timestamp"], quantity=Decimal("0"))

        if opt_act.trades:
            n_opt_trade += len(opt_act.trades)

        state, reward, done, info = env.step(opt_act, hdg_act)
        step_i += 1

        log = info["log"]
        ts_list.append(state["timestamp"])
        nv_list.append(float(info["account"].net_value))
        opt_fee_hist.append(float(log.option_fee))
        hdg_fee_hist.append(float(log.hedge_fee))
        turnover_hist.append(cum_turnover)

        # 滚动 RV：用永续 log_return 特征的第一个分量（feature 顺序见 data_handler）
        try:
            feat = state["features"]
            ret = float(feat[0]) if len(feat) else 0.0
        except Exception:
            ret = 0.0
        rv_win.append(ret)
        if len(rv_win) > lookback_h:
            rv_win.pop(0)

        if step_i % 500 == 0:
            print(f"  [run] {signal} h={hedge_every_h} thr={hedge_threshold} step {step_i} nv={nv_list[-1]:.4f}", flush=True)

    return {
        "signal": signal, "hedge_threshold": hedge_threshold, "hedge_every_h": hedge_every_h,
        "timestamps": ts_list, "net_value": np.array(nv_list),
        "option_fee": np.array(opt_fee_hist), "hedge_fee": np.array(hdg_fee_hist),
        "turnover": np.array(turnover_hist),
        "n_hedge": n_hedge, "n_opt_trade": n_opt_trade, "steps": step_i,
    }


# ---------- 费用外推 ----------
def adjust_for_fee(result: dict, fee_mult: float) -> np.ndarray:
    """费用线性可加假设：净值_adj(t) = 净值_1x(t) - (mult-1)*(期权费+对冲费)(t)"""
    extra = (fee_mult - 1.0) * (result["option_fee"] + result["hedge_fee"])
    return result["net_value"] - extra


# ---------- 指标（统一口径，逐小时净值 → 日收益） ----------
def metrics(net_value: np.ndarray, timestamps: Optional[list] = None) -> dict:
    nv = np.asarray(net_value, dtype=float)
    if nv.size < 2:
        return {}
    # 逐小时收益 → 日收益（每 24 点重采样，与 evaluation/metrics.py 的 hourly_sampling=24 一致）
    daily = nv[::24] if nv.size >= 48 else nv
    rets = np.diff(daily) / daily[:-1]
    total_return = (nv[-1] - nv[0]) / nv[0]
    vol = float(np.std(rets) * np.sqrt(365)) if rets.size else 0.0
    sharpe = float(np.mean(rets) / np.std(rets) * np.sqrt(365)) if rets.size and np.std(rets) > 0 else 0.0
    cummax = np.maximum.accumulate(nv)
    mdd = float(np.max((cummax - nv) / np.where(cummax == 0, 1e-12, cummax))) if nv.size else 0.0
    calmar = float(total_return / mdd) if mdd > 0 else 0.0
    return {"total_return": round(total_return, 4), "ann_vol": round(vol, 4),
            "sharpe": round(sharpe, 3), "mdd": round(mdd, 4), "calmar": round(calmar, 3),
            "n_days": int(nv.size / 24)}


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = run_strategy(signal="oracle", hedge_threshold=0.1, hedge_every_h=1, verbose=True)
    print("elapsed %.1fs" % (time.time() - t0), "| steps", r["steps"], "| hedges", r["n_hedge"])
    print("metrics 1x:", metrics(r["net_value"]))
    for m in (2, 5, 10):
        print(f"metrics {m}x:", metrics(adjust_for_fee(r, m)))