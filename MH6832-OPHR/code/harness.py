# -*- coding: utf-8 -*-
"""
共享回测 harness v2（项目口径唯一来源）

相对 v1 的修复（均由 FIX 开关控制，可单独关闭做 ablation）：
  iv_scale     IV(百分数) 与 RV(年化小数) 量纲对齐，避免 Oracle 恒做空
  delta_unit   永续对冲量按 USD 名义计价 + greeks 中 delta 用 +=，修复 5 万倍缩小与符号反转
  perp_fee     永续手续费按 deribit 费率计收（官方代码硬编码为 0）
  rule_signal  rule 信号改用真实 24h 已实现波动率，不再取 feature_0
  reversal     支持 +1 <-> -1 直接反手
  rollover     持仓到期 < 41 天强制平仓、选仓时排除 < 41 天的到期日，绕开官方 expire() 假跳变

用法：
    from harness import run_strategy, set_fix
    r = run_strategy(signal="oracle", hedge_threshold=0.1, hedge_every_h=1)
    set_fix(rollover=False)   # 逐项关掉做 ablation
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
from env.data.data_handler import DataHandler
from env.base_env import BaseEnv
from env.rl_env import RLEnv
from env.base.action import OptionAction, HedgeAction
from hedgers.delta_hedger import DeltaThresholdHedger
from oracle.oracle_policy import OraclePolicy

START = datetime.datetime(2024, 1, 2)
END = datetime.datetime(2024, 3, 31, 23, 0)

_CFG_ENV = yaml.safe_load(open(os.path.join(REPO, "configs/env_config.yaml"), encoding="utf-8"))
_PM = {k: {kk: Decimal(str(vv)) for kk, vv in v.items()} for k, v in _CFG_ENV["pm_config"].items()}

# ---------------- 修复开关 ----------------
FIX = {
    "iv_scale": True,
    "delta_unit": True,
    "perp_fee": True,
    "rule_signal": True,
    "reversal": True,
    "rollover": True,
    "flat_perp": True,      # 期权空仓/换月时同步平清残留永续敞口
    "perp_size": True,      # 永续合约乘数统一为 1（官方 10 与 positions 的 1 不一致，影响净值）
}
PERP_FEE_RATE = 0.0005       # Deribit 永续 taker 0.05%
ROLL_DAYS = 41               # 剩余到期 <= 41 天则换月（数据在 40 天时下线）


def set_fix(**kw):
    for k, v in kw.items():
        if k not in FIX:
            raise KeyError(f"未知开关 {k}，可选：{list(FIX)}")
        FIX[k] = bool(v)
    return dict(FIX)


# ---------------- 修复后的 Env ----------------
class BaseEnvV2(BaseEnv):
    """覆写 greeks：永续净头寸（USD 名义）应换算回 BTC 等效 delta 后相加"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 官方 _perpetual_contract_size=10，而 PerpetualPosition.contract_size=1。
        # 该乘数直接进入 _simulate_pnl 的永续盈亏，实测会让恒做空基准差约 0.4pp，
        # 因此不默认修改，而是由 FIX["perp_size"] 显式控制。
        self._perpetual_contract_size = Decimal("1") if FIX["perp_size"] else Decimal("10")

    def _update_greeks(self, tick):
        delta = Decimal("0")
        gamma = Decimal("0")
        theta = Decimal("0")
        vega = Decimal("0")
        for symbol, option_position in self._positions.option_positions.items():
            if option_position.net_quantity == 0:
                continue
            option = self._option_chain.calls.get(symbol)
            if option is None:
                option = self._option_chain.puts.get(symbol)
            if option is None:
                continue
            delta += option.delta * option_position.net_quantity
            gamma += option.gamma * option_position.net_quantity
            theta += option.theta * option_position.net_quantity
            vega += option.vega * option_position.net_quantity

        pq = self._positions.perpetual_position.net_quantity
        if FIX["delta_unit"] and tick.perpetual.mark_price:
            # 净头寸是 USD 名义，除以价格换算成 BTC 等效 delta；
            # 永续多头在币价上涨时 delta 为正，与期权 delta 同向相加，故用 +=
            delta += pq / tick.perpetual.mark_price
        else:
            delta -= pq / tick.perpetual.mark_price

        self._positions.delta = delta
        self._positions.gamma = gamma
        self._positions.theta = theta
        self._positions.vega = vega


# ---------------- 选 ATM 跨式 ----------------
def _days_to_expiry(exp, ts) -> int:
    try:
        return (exp - ts).days
    except TypeError:
        return 999


def select_atm_straddle(options_chain: dict, underlying_price, ts=None) -> tuple:
    if not options_chain:
        return None, None
    up = float(underlying_price)

    candidates = list(options_chain.items())
    if FIX["rollover"] and ts is not None:
        # 排除即将下线（< 41 天到期）的合约，避免持仓期间从数据中消失
        filtered = [(s, o) for s, o in candidates if _days_to_expiry(o.expiration, ts) > ROLL_DAYS]
        if filtered:
            candidates = filtered

    best_strike, expiry, min_diff = None, None, float("inf")
    for sym, opt in candidates:
        d = abs(float(opt.strike_price) - up)
        if d < min_diff:
            min_diff, best_strike, expiry = d, opt.strike_price, opt.expiration
    if best_strike is None:
        return None, None

    call_sym = put_sym = None
    for sym, opt in candidates:
        if opt.strike_price == best_strike and opt.expiration == expiry:
            if "-C" in sym:
                call_sym = sym
            elif "-P" in sym:
                put_sym = sym
    return call_sym, put_sym


def _needs_roll(position, ts) -> bool:
    """持仓合约剩余到期 <= 41 天，必须换月（否则会触发官方 expire 假跳变）"""
    if not FIX["rollover"] or ts is None:
        return False
    for sym, pos in position.option_positions.items():
        if pos.net_quantity == 0:
            continue
        exp = getattr(getattr(pos, "option", None), "expiration", None)
        if exp is not None and _days_to_expiry(exp, ts) <= ROLL_DAYS:
            return True
    return False


def build_option_action(state, position, direction) -> OptionAction:
    ts = state["timestamp"]
    act = OptionAction(timestamp=ts, trades={})

    held = {s: p for s, p in position.option_positions.items() if p.net_quantity != 0}

    # 规则一：需要换月 → 全部平掉，下一步再按信号建仓
    if held and _needs_roll(position, ts):
        for sym, pos in held.items():
            act.trades[sym] = -pos.net_quantity
        return act

    if direction == 0:
        for sym, pos in held.items():
            act.trades[sym] = -pos.net_quantity
        return act

    # 目标方向
    target = Decimal("1") if direction == 1 else Decimal("-1")

    # 已持仓：同向则不动；反向则先平后开（v1 不支持反手）
    if held:
        cur = sum((p.net_quantity for p in held.values()), Decimal("0"))
        if (cur > 0) == (target > 0):
            return act
        if not FIX["reversal"]:
            return act
        for sym, pos in held.items():
            act.trades[sym] = act.trades.get(sym, Decimal("0")) - pos.net_quantity

    chain = state.get("options_chain", {})
    if not chain:
        return act
    first = next(iter(chain.values()))
    c, p = select_atm_straddle(chain, first.underlying_price, ts)
    if c and p:
        act.trades[c] = act.trades.get(c, Decimal("0")) + target
        act.trades[p] = act.trades.get(p, Decimal("0")) + target

    act.trades = {k: v for k, v in act.trades.items() if v != 0}
    return act


def build_hedge_action(state, hedger, price: Optional[float] = None):
    """返回 (HedgeAction, usd_notional)；usd_notional 用于手续费与换手统计"""
    g = state["greeks"]
    delta, gamma, theta, vega = g[0], g[1], g[2], g[3]
    chain = state.get("options_chain", {})
    mark = price
    if mark is None and chain:
        mark = float(next(iter(chain.values())).underlying_price)
    # 必须传 mark_price：PriceMoveHedger 等价格触发型对冲器依赖它，传空会全部失效
    market_info = {"mark_price": mark} if mark is not None else {}
    qty = hedger.compute_hedge(delta, gamma, theta, vega, position_info={}, market_info=market_info)
    qty = Decimal(str(qty))
    if qty == 0 or not mark:
        return HedgeAction(timestamp=state["timestamp"], quantity=Decimal("0")), 0.0

    if FIX["delta_unit"]:
        usd = qty * Decimal(str(mark))
        return HedgeAction(timestamp=state["timestamp"], quantity=usd), float(abs(usd))
    return HedgeAction(timestamp=state["timestamp"], quantity=qty), float(abs(qty))


# ---------------- 信号 ----------------
def _align_iv(iv: float) -> float:
    if FIX["iv_scale"] and iv is not None and iv > 3.0:
        return iv / 100.0
    return iv


def make_signal_fn(mode: str, beta: float = 0.1, lookback_h: int = 24):
    oracle = OraclePolicy(beta=beta, lookforward_window=168, delta_threshold=0.1)

    def fn(state, info, hist_rv):
        if mode == "long":
            return 1
        if mode == "short":
            return -1

        iv = _align_iv(oracle.get_current_iv(state))
        if iv is None or iv <= 0:
            return 0

        if mode == "oracle":
            frv = oracle.calculate_future_rv(state, info)
            if frv >= iv * (1 + beta):
                return 1
            if frv <= iv * (1 - beta):
                return -1
            return 0

        if mode == "rule":
            if hist_rv is None:
                return 0
            if hist_rv >= iv * (1 + beta):
                return 1
            if hist_rv <= iv * (1 - beta):
                return -1
            return 0

        raise ValueError(mode)

    return fn


# ---------------- 过去 RV 表（rule 信号用，无前视） ----------------
_RV_CACHE = {}

# rv_h-hours_24 与未来 24h RV 相关系数达 0.92（P4 实测），高度疑似前视/时间对齐错误，
# 默认改用 mark_price 自算的过去 24h 年化 RV。改回 "col" 仅用于对照。
RULE_RV_SOURCE = "self"   # "self" = 自算（默认） | "col" = 官方 rv_h-hours_24（疑似泄漏）


def _load_rv_map(source: str = None):
    src = RULE_RV_SOURCE if source is None else source
    key = "map_" + src
    if key in _RV_CACHE:
        return _RV_CACHE[key]

    import pandas as pd
    p = os.path.join(REPO, "sample_data", "BTC", "perp.parquet")
    df = pd.read_parquet(p)
    ts_col = "timestamp" if "timestamp" in df.columns else df.columns[0]
    m = {}

    if src == "self":
        px = pd.to_numeric(df["mark_price"], errors="coerce")
        lr = np.log(px / px.shift(1))
        rv = lr.rolling(24, min_periods=24).std() * np.sqrt(24 * 365)
        series = rv
    else:
        series = pd.to_numeric(df["rv_h-hours_24"], errors="coerce")

    for t, v in zip(df[ts_col], series):
        m[pd.Timestamp(t).to_pydatetime()] = float(v) if v == v else None

    _RV_CACHE[key] = m
    valid = [v for v in m.values() if v is not None]
    print(f"[rv] source={src} 有效点={len(valid)} 均值={np.mean(valid):.4f}")
    return m


# ---------------- 主回测 ----------------
def run_strategy(signal: str = "oracle", hedge_threshold: float = 0.1, hedge_every_h: int = 1,
                 start: datetime.datetime = START, end: datetime.datetime = END,
                 beta: float = 0.1, lookback_h: int = 24, verbose: bool = False,
                 perp_fee_rate: Optional[float] = None, hedger=None,
                 hedger_selector=None) -> dict:
    """hedger: 全程固定使用的对冲器实例
    hedger_selector: 可选回调 (step_i, state, info) -> hedger，用于 P3 的动态路由实验；
                     仅在到达 hedge_every_h 调仓点时调用，返回 None 则沿用上一个。
    """
    dh = DataHandler(
        start_date=start, end_date=end, crypto="BTC",
        options_chain_path="sample_data/BTC/option_chain",
        perpetual_data_path="sample_data/BTC/perp.parquet",
        volatility_ticker_path="sample_data/BTC/volticker.parquet",
    )
    base = BaseEnvV2(dh, {"episode_length": 1, "option_interval": 60, "hedge_interval": 60,
                          "include_volatility_tickers": True}, crypto="BTC", pm_config=_PM)
    env = RLEnv(base)
    state, info = env.reset(start, end)
    base._end_time = end

    sig_fn = make_signal_fn(signal, beta=beta, lookback_h=lookback_h)
    if hedger is None:
        hedger = DeltaThresholdHedger(delta_threshold=hedge_threshold, hedge_ratio=1.0)
    fee_rate = PERP_FEE_RATE if perp_fee_rate is None else perp_fee_rate
    rv_map = _load_rv_map() if signal == "rule" else None

    ts_list, nv_list = [], []
    opt_fee_hist, hdg_fee_hist, perp_fee_hist = [], [], []
    turnover_hist = []
    cum_turnover = 0.0
    cum_perp_fee = 0.0
    n_hedge = n_opt_trade = 0
    naked_steps = 0
    dir_count = {1: 0, 0: 0, -1: 0}
    done = False
    step_i = 0
    cur_hedger = hedger

    while not done:
        ts = state["timestamp"]
        hist_rv = rv_map.get(ts) if rv_map is not None else None

        direction = sig_fn(state, info, hist_rv)
        dir_count[direction] = dir_count.get(direction, 0) + 1
        opt_act = build_option_action(state, info["position"], direction)

        chain = state.get("options_chain", {})
        mark = float(next(iter(chain.values())).underlying_price) if chain else None

        # 判断本步是否会清空期权（空仓信号或换月平仓）
        held_opt = any(p.net_quantity != 0 for p in info["position"].option_positions.values())
        will_flat = held_opt and (direction == 0 or _needs_roll(info["position"], ts))
        pq = info["position"].perpetual_position.net_quantity

        if FIX["flat_perp"] and will_flat and pq != 0:
            # 期权即将清空时同步平掉残留永续，避免裸露方向敞口
            usd = float(abs(pq))
            hdg_act = HedgeAction(timestamp=ts, quantity=Decimal("-1") * pq)
            n_hedge += 1
            cum_turnover += usd
            if FIX["perp_fee"] and mark:
                cum_perp_fee += usd / mark * fee_rate
        elif step_i % max(1, hedge_every_h) == 0:
            if hedger_selector is not None:
                picked = hedger_selector(step_i, state, info)
                if picked is not None:
                    cur_hedger = picked
            hdg_act, usd = build_hedge_action(state, cur_hedger, mark)
            if usd > 0:
                n_hedge += 1
                cum_turnover += usd
                if FIX["perp_fee"]:
                    px = mark if mark else 1.0
                    cum_perp_fee += usd / px * fee_rate
        else:
            hdg_act = HedgeAction(timestamp=ts, quantity=Decimal("0"))

        if opt_act.trades:
            n_opt_trade += len(opt_act.trades)

        state, reward, done, info = env.step(opt_act, hdg_act)
        step_i += 1

        # 诊断：期权已清空但仍持有永续的裸敞口小时数
        pos_a = info["position"]
        if not any(p.net_quantity != 0 for p in pos_a.option_positions.values()) \
                and pos_a.perpetual_position.net_quantity != 0:
            naked_steps += 1

        log = info["log"]
        nv_raw = float(info["account"].net_value)
        ts_list.append(state["timestamp"])
        nv_list.append(nv_raw - cum_perp_fee)  # 外部扣除永续手续费
        opt_fee_hist.append(float(log.option_fee))
        hdg_fee_hist.append(cum_perp_fee)
        perp_fee_hist.append(cum_perp_fee)
        turnover_hist.append(cum_turnover)

        if verbose and step_i % 500 == 0:
            print(f"  [run] {signal} h={hedge_every_h} thr={hedge_threshold} "
                  f"step {step_i} nv={nv_list[-1]:.4f} dirs={dir_count}", flush=True)

    return {
        "signal": signal, "hedge_threshold": hedge_threshold, "hedge_every_h": hedge_every_h,
        "timestamps": ts_list, "net_value": np.array(nv_list),
        "option_fee": np.array(opt_fee_hist), "hedge_fee": np.array(hdg_fee_hist),
        "perp_fee": np.array(perp_fee_hist),
        "turnover": np.array(turnover_hist),
        "n_hedge": n_hedge, "n_opt_trade": n_opt_trade, "steps": step_i,
        "naked_perp_steps": naked_steps,
        "dir_count": dir_count, "fix": dict(FIX), "perp_fee_rate": fee_rate,
    }


# ---------------- 费用外推 ----------------
def adjust_for_fee(result: dict, fee_mult: float) -> np.ndarray:
    extra = (fee_mult - 1.0) * (result["option_fee"] + result["hedge_fee"])
    return result["net_value"] - extra


# ---------------- 指标 ----------------
def metrics(net_value: np.ndarray, timestamps: Optional[list] = None) -> dict:
    nv = np.asarray(net_value, dtype=float)
    if nv.size < 2:
        return {}
    daily = nv[::24] if nv.size >= 48 else nv
    rets = np.diff(daily) / daily[:-1]
    total_return = (nv[-1] - nv[0]) / nv[0]
    vol = float(np.std(rets) * np.sqrt(365)) if rets.size else 0.0
    sharpe = float(np.mean(rets) / np.std(rets) * np.sqrt(365)) if rets.size and np.std(rets) > 0 else 0.0
    cummax = np.maximum.accumulate(nv)
    mdd = float(np.max((cummax - nv) / np.where(cummax == 0, 1e-12, cummax))) if nv.size else 0.0
    calmar = float(total_return / mdd) if mdd > 0 else 0.0
    return {"total_return": round(total_return, 4), "ann_vol": round(vol, 4),
            "sharpe": round(sharpe, 4), "mdd": round(mdd, 4), "calmar": round(calmar, 4),
            "n_days": int(nv.size / 24)}


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = run_strategy(signal="oracle", hedge_threshold=0.1, hedge_every_h=1, verbose=True)
    print("elapsed %.1fs" % (time.time() - t0), "| steps", r["steps"], "| hedges", r["n_hedge"])
    print("direction counts:", r["dir_count"])
    print("perp_fee total:", float(r["perp_fee"][-1]))
    print("metrics 1x:", metrics(r["net_value"]))
