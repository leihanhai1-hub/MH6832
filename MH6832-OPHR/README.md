# MH6832 · OPHR 项目仓库

南洋理工大学 MH6832 Reinforcement Learning for Finance 小组项目。

**论文**：Chen, Z., Cai, X., Qin, M., & An, B. (2025). *OPHR: Mastering Volatility Trading with Multi-Agent Deep Reinforcement Learning*. NeurIPS 2025.

**组员**：WAN SSU-KAI / YANG YEQIN / LEI HANHAI / WANG JIACHONG

**关键日期**：Presentation 12 月 18–19 日（15 分钟含 Q&A）｜Report 12 月 23 日 23:59，5 页上限

---

## 当前状态：底座 v2 已冻结

> **v2（2026-12-15）为唯一有效口径。此前所有数字作废，任何人不得引用。**
> 旧结果已归档到 `results/legacy_v1/`，仅作对照证据。

我们不只复现 OPHR，更要审计它。在官方发布的 91 天 BTC 样本上逐项修复环境缺陷，回答：论文报告的绩效从哪来、在什么条件下成立。

## 一句话结论

**官方开源的代码 + 官方样本数据，默认状态下 Oracle 策略是 100% 单边做空，全部正收益来自一次到期结算的记账跳变；修掉量纲错配后，同一策略在 91 天内亏损 5%。**

## 逐项修复的累积影响

| 累积修复 | 总收益 | Sharpe | 最大单步变动 |
|---|---|---|---|
| 官方原样（as-released） | **+2.40%** | 1.42 | 0.3334 |
| + iv_scale（IV/RV 量纲） | **−5.47%** | −6.20 | 0.0730 |
| + delta_unit（对冲单位） | −5.40% | −6.48 | 0.0717 |
| + perp_fee（永续费率） | −5.43% | −6.51 | 0.0717 |
| + reversal（支持反手） | −4.63% | −7.45 | 0.0302 |
| + rollover（换月） | −4.63% | −7.40 | 0.0302 |

**只修 IV/RV 量纲这一条，收益就翻转 7.87 个百分点。** 后面四条加起来只挽回 0.84pp。

## 修复后：信息集价值排序（24h 调仓）

| 信号 | 信息集 | 总收益 | Sharpe |
|---|---|---|---|
| short 恒做空 | 无信息 | **−0.10%** | −0.16 |
| oracle | 真·未来标签 | −4.63% | −7.40 |
| rule（自算历史 RV） | 仅过去信息 | −10.70% | −10.34 |

在这 91 天里，**任何择时判断都是负价值**，什么都不做亏得最少。

## 目录

```
docs/       共享进度、执行方案、课程 guidelines、报告模板、P2 结果说明
code/       我们的代码（不含官方仓库）
results/    实验输出；legacy_v1/ 为已作废的旧结果
slides/     演示文稿
report/     LaTeX 报告
```

## 环境准备

先克隆官方代码（约 33 MB 数据，未放入本仓库）：

```bash
git clone https://github.com/Edwicn/OPHR-MasteringVolatilityTradingwithMultiAgentDeepReinforcementLearning.git OPHR_repo
```

安装依赖（不需要 torch，我们只跑评估）：

```bash
pip install pandas numpy polars pyarrow pyyaml matplotlib scipy
```

设置官方仓库路径：

```powershell
setx OPHR_REPO "C:\path\to\OPHR_repo"      # 永久生效，需重开终端
$env:OPHR_REPO = "C:\path\to\OPHR_repo"    # 仅当前终端
```

## 怎么跑

```bash
cd code
python harness.py         # 单次全窗口回测，约 70 秒
python scan_freq_v2.py    # 频率 × 成本扫描（12 组并行，约 2 分钟）→ results/
python ablation_v2.py     # 逐项修复累积 ablation（7 组并行）→ results/
python plot_v2.py         # 出两张图
```

复用共享口径：

```python
import harness
from harness import run_strategy, metrics, set_fix

r = run_strategy(signal="oracle", hedge_threshold=0.1, hedge_every_h=24)
print(metrics(r["net_value"]), r["dir_count"])

set_fix(rollover=False)   # 逐项关掉做 ablation
```

`signal` 可选：`oracle`（含未来标签，上界）/ `rule`（仅历史 RV）/ `long` / `short`。

## 数据事实（已实测核对）

| 项目 | 实际情况 |
|---|---|
| 币种 | **只有 BTC**，没有 ETH |
| 区间 | 2024-01-01 至 2024-03-31，91 天、2184 小时步；实际回测 2151 步（01-02 08:00 起） |
| 期权链 | 91 个日文件；**36 天有 1 个到期日、55 天有 2 个**；2024-03-05 只有 22 小时快照 |
| 合约下线 | 每个到期日在距到期 **40 天**时从快照中消失（数据为 40 天滚动窗口） |
| 特征 | `perp.parquet` 共 1187 列，模型实际使用 `iloc[105:1010]` 的 905 列 |
| 未来标签 | 末尾 **12 列**：`log_return_next_*` 与 `volatility_next_*` 各 6 个（3/6/9/12/18/24h） |
| Deep Hedger | 配置引用 10 个 `models/*.pt`，仓库无 `models` 目录，HR-Agent 无法原样运行 |
| 训练数据 | 论文用的 2019–2022 未发布；91 天仅约 6.5 个不重叠 episode，重训不可行 |
| 永续手续费 | 官方代码中恒为 0（`PerpetualPosition.trade` 里 `self.fee = Decimal(0)`） |

## ⚠️ 泄漏列警告

`perp.parquet` 第 1169 列的 **`rv_h-hours_24`** 看起来像「过去 24 小时 RV」，实际与未来 24 小时 RV 的相关系数达 **0.9169**（正常波动率聚集只应在 0.5 左右），高度疑似前视或时间对齐错误。

它位于作者的特征切片 `iloc[105:1010]` **之外**——说明作者自己知道不能用它。

**结论：任何特征工程都不得使用 `rv_h-hours_*` 这四列。** 需要历史 RV 时用 `mark_price` 自算：

```python
lr = np.log(px / px.shift(1))
rv = lr.rolling(24, min_periods=24).std() * np.sqrt(24 * 365)
```

已验证：模型实际使用的 905 个特征列与三个未来标签的相关性最高仅 0.45，**没有泄漏列混进模型输入**。

## 六个修复开关

| 开关 | 修复内容 |
|---|---|
| `iv_scale` | IV（百分数）与 RV（年化小数）量纲对齐，避免 Oracle 恒做空 |
| `delta_unit` | 永续对冲按 USD 名义计价，greeks 中 delta 用 `+=`，修复约 5 万倍缩小与符号反转 |
| `perp_fee` | 永续费按 0.05% 计收，计入净值 |
| `rule_signal` | rule 信号改用 `mark_price` 自算的过去 24h 年化 RV |
| `reversal` | 支持 +1 ↔ −1 直接反手 |
| `rollover` | 剩余到期 ≤41 天强制平仓、选仓排除 ≤41 天的到期日，绕开官方 `expire()` 假跳变 |

## 口径约定（必须遵守）

1. 测试窗口固定，不切分、不改动。
2. 指标唯一来源为 `code/harness.py` 的 `metrics()`，不要另写。
3. 初始资金 `initial_capital = 10` BTC，报告前归一化。
4. 结论必须加限定语「在论文发布的 91 天 BTC 样本内」，**不与原文报告的绝对值比较**——我们没有 2019–2022 训练数据，也没有 Deep Hedger 权重。
5. 结论写成「X 在 Y 条件下成立、在 Z 条件下失效」，不写「我们提升了 2%」。
6. 报告里同时给总收益与 Sharpe：年化波动仅约 2.5%，Sharpe 绝对值会被小分母放大。

## 协作方式

- 每人只改自己负责的脚本和自己名下的 `results/` 文件。
- 提交信息写清做了什么，例如 `P3: 33 个规则对冲器全窗口扫描`。
- 任何写进报告的数字，都必须能在 `results/` 找到对应 CSV，Q&A 时能现场打开。
