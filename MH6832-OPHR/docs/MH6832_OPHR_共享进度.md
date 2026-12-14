# MH6832 · OPHR 组内共享进度

> 论文：Chen, Z., Cai, X., Qin, M., & An, B. (2025). OPHR: Mastering Volatility Trading with Multi-Agent Deep Reinforcement Learning. NeurIPS 2025.
> 组员：WAN SSU-KAI / YANG YEQIN / LEI HANHAI / WANG JIACHONG
> Presentation：12 月 18 或 19 日（15 分钟含 Q&A）｜Report：12 月 23 日 23:59，5 页上限
> 本页用途：统一口径、共享提示词、沉淀结果。任何人跑出新数字，直接追加到「结果区」并注明配置名。

---

## 一、项目一句话

我们不复现 OPHR，我们检验它：在论文官方发布的 91 天 BTC 样本上，把「OPHR 的超额收益」拆成三块——择时信号、对冲器池、切换频率，逐一量化，回答它到底赢在哪、在什么条件下还成立。

## 二、硬约定（所有人必须遵守）

1. 测试窗口固定 2024-01-02 00:00 至 2024-03-31 23:00，不切分、不改动。
2. 指标唯一来源：`project/harness.py` 里的 `metrics()`，禁止自行实现第二套。
3. 初始资金 `initial_capital = 10`，报告前归一化。
4. 结果统一写到 `results/{实验名}.csv`，字段固定为 `config, sharpe, mdd, total_return, turnover, n_hedge`。
5. 所有结论加样本限定语：「在论文发布的 91 天 BTC 样本内」。不与原文报告的绝对值比较——我们没有 2019–2022 训练数据，也没有 Deep Hedger 权重。
6. 结论写成「X 在 Y 条件下成立、在 Z 条件下失效」，不写「我们提升了 2%」。

## 三、数据与环境事实（已核实，可直接引用）

| 项目 | 核实结果 |
|---|---|
| 数据范围 | 仅 BTC，2024-01-01 至 2024-03-31，91 天、2184 小时步，无 ETH |
| 期权链 | 每小时 1 个快照，每天约 106 合约，每个日文件仅 1 个到期日 |
| 永续 | 每小时 25 档盘口 + funding + 1061 个 feature 列 |
| 未来标签 | 末 6 列 volatility_next_3/6/9/12/18/24h，已排除在特征之外，推断无前视 |
| Deep Hedger 权重 | 配置引用 10 个 models/*.pt，仓库无 models 目录，HR-Agent 无法原样跑 |
| 训练数据 | 论文用的 2019–2022 未发布；91 天仅 6.5 个不重叠 episode（episode=14 天） |
| 关键超参 | n_hr = 24 小时（决策间隔，不是「24 种方法」）；对冲器池 30 个 |
| 费率设定 | 期权 0.03%/张、永续 0、第二腿免费（Deribit） |

## 四、代码与运行环境（已跑通）

- 仓库：`C:\Users\harry\Desktop\OPHR_repo`（官方代码，未改动）
- 我们的代码：`OPHR_repo\project\`
  - `harness.py` —— 共享回测器，不依赖 torch，一次全窗口约 25–36 秒
  - `scan_freq.py` —— 方向一：频率 × 费率扫描
- Python 环境：`C:\Users\harry\Desktop\ophr_env\Scripts\python.exe`（已装 pandas / polars / pyarrow / pyyaml / matplotlib）
- 跑法：`& "C:\Users\harry\Desktop\ophr_env\Scripts\python.exe" scan_freq.py`

接口速查：

```python
from harness import run_strategy, adjust_for_fee, metrics
r = run_strategy(signal="oracle", hedge_threshold=0.1, hedge_every_h=1)
# signal: oracle（含未来信息的上界）/ rule（无前视）/ long（恒多 vol）/ short（恒空 vol）
# r 含 net_value, option_fee, hedge_fee, turnover, n_hedge, steps
```

## 五、四个人的提示词（各自复制给 AI 用）

### P1 · 叙事与统稿

```
你是我的小组作业助理。任务：为 MH6832 课程项目写 Q1（论文贡献与局限），
对象是 NeurIPS 2025 论文 OPHR（Chen et al., 多智能体 RL 做加密期权波动率交易）。
要求：
1. 贡献写三条：首个专门做期权波动率交易的 RL 框架；OP（择时）+ HR（路由对冲）双智能体；
   在 BTC/ETH 2021–2024 上跑赢传统与 ML 基线。
2. 局限写四条，每条必须配一条可核查的证据（不是泛泛而谈）：
   (a) Oracle 蒸馏用未来已实现波动率造标签，未做去前视消融；
   (b) 可复现性受限：只发布 91 天 BTC、缺 Deep Hedger 权重、README 为空；
   (c) 统计薄弱：单次训练、单段窗口、无种子方差与置信区间；
   (d) 仅加密期权、费率偏乐观；HR 为离散 30 选 1 且每 24 小时才换。
3. 语言克制，不嘲讽论文；每条局限后面用一句话说明「我们组怎么处理它」。
4. 篇幅 1000–1100 字，不要列表套列表。
```

### P3 · 对冲器池与路由

```
你是我的小组作业助理，负责 MH6832 项目的方向二：对冲器池的归因。
背景：论文 OPHR 的 HR-Agent 在 30 个对冲器里每 24 小时选一个（18 个 delta 阈值 0.00–0.90、
若干价格触发型、10 个 Deep Hedger）。我们要回答「路由是否必要」。
环境已就绪：C:\Users\harry\Desktop\OPHR_repo\project\harness.py，调用 run_strategy(hedge_threshold=t, hedge_every_h=24)。
任务：
1. 写脚本把 30 个规则对冲器逐个跑满 91 天（delta 阈值 0.00/0.01/0.02/0.04/0.06/0.08/0.10/0.12/0.15/0.20/0.25/0.30/0.40/0.50/0.60/0.70/0.80/0.90），
   每个输出 Sharpe、MDD、总收益，存 results/pool_scan.csv。
2. 画按 Sharpe 排序的条形图，并加一条「每 24 小时事后选当期最优对冲器」的上界水平线。
3. 用状态特征（ATM IV、gamma、vega、近 24 小时 RV、持仓方向）训一个 XGBoost 预测
   「当期 24 小时内 30 个对冲器里哪个相对最优」，时间序列不重叠切分，只报样本外。
4. 结论必须写成三档对比：最优固定对冲器 / XGBoost 路由 / 事后最优上界。
   如果 XGBoost 达到上界的大部分，说明收益来自池子的丰富度而非 RL；反之说明状态依赖的选择有价值。
注意：不修改 harness 的 metrics 口径；Deep Hedger 因缺权重不可用，明确写进报告的局限。
```

### P4 · 信号来源与统计

```
你是我的小组作业助理，负责 MH6832 项目的方向三：择时收益的来源归因。
背景：论文先用 Oracle（比较「未来」已实现波动率与当前 IV，超阈值做多/做空 ATM 跨式）
蒸馏给 OP-Agent，再交替训练。我们怀疑收益里有相当部分来自前视标签。
环境：C:\Users\harry\Desktop\OPHR_repo\project\harness.py，run_strategy(signal=...) 已支持
oracle / rule / long / short 四种信号，rule 用过去 24 小时 RV 与当前 IV 比较，无前视。
任务：
1. 跑四条曲线：oracle、rule（beta=0.1）、long（恒做多 vol）、short（恒做空 vol），同窗口、同指标。
2. 算信号命中率：信号方向与随后 24 小时 RV 相对 IV 的变化是否一致。
3. 对 oracle 与 rule 的 Sharpe 差值做 bootstrap（重采样日收益 1000 次），报 95% 区间。
4. 按 IV 水平（用 volticker 的 1d_current 分位数）把窗口切成高/中/低三段，分别报 Sharpe。
5. 结论写成：把前视窗口换成后视窗口后收益从 X 掉到 Y，其中多少是 RL 真正学到的、多少是标签给的。
不要夸大：91 天样本只能给方向性结论，必须写明。
```

### P2 · 地基与频率（我，已完成第一版）

见第六节。

## 六、结果区 · 方向一（P2，已跑出）

配置：Oracle 信号 + 单一 delta 阈值 0.1 对冲器，全窗口 2151 步，1 倍费率。

| 调仓间隔 | 对冲次数 | 累计名义换手 | Sharpe | 总收益 | MDD |
|---|---|---|---|---|---|
| 1 小时 | 2067 | 1034.5 | 1.383 | 2.34% | 1.56% |
| 2 小时 | 1032 | 516.6 | 1.398 | 2.36% | 1.55% |
| 3 小时 | 688 | 344.4 | 1.402 | 2.37% | 1.54% |
| 6 小时 | 345 | 172.4 | 1.407 | 2.38% | 1.54% |
| 12 小时 | 173 | 86.3 | 1.409 | 2.38% | 1.53% |
| 24 小时 | 86 | 43.2 | 1.410 | 2.39% | 1.53% |

费率敏感性（费用线性外推）：

| 配置 | 1× | 2× | 5× | 10× |
|---|---|---|---|---|
| 1 小时 | 1.383 | 1.380 | 1.369 | 1.352 |
| 24 小时 | 1.410 | 1.407 | 1.397 | 1.379 |

三个发现：

1. Sharpe 随调仓频率下降而单调上升（1.383 → 1.410）。提高调仓频率在这个样本里没有换来风险改善——MDD 只从 1.56% 降到 1.53%，而换手增加 24 倍。
2. 期权费总量极小（全窗口 0.0012，初始净值 10），乘 10 倍费率 Sharpe 只掉 0.03，所以「交易成本」在论文设定下几乎不构成约束。
3. 更关键：永续合约的手续费在代码里恒为 0（`env/base/positions.py` 中 `PerpetualPosition.trade` 里 `self.fee = Decimal(0)`，从未按 `fee_config` 计算），也就是说 2067 次对冲没有任何成本。这解释了为什么高频对冲看不出代价。

由此得到的条件性结论（暂定，待 P4 用无前视信号复核）：论文框架的最优调仓频率落在「越低越好」一侧，说明 delta 对冲本身几乎只产生成本、不产生风险收益；一旦引入真实的永续 taker 费，结论会反转，而这种反转在论文的零费设定下无法被观察到。

产出文件：`results/freq_scan.csv`、`results/freq_scan.png`、`results/freq_scan_nav.csv`

## 七、下一步

- P2：把 turnover × 永续费率做成第二维（0 / 0.02% / 0.05%），补上「成本阈值 f*」；再把 delta 阈值一起扫（0.1 / 0.2 / 0.3），确认不是阈值特例。
- P3：30 个对冲器全跑 + XGBoost 路由（关键路径）。
- P4：四条信号曲线 + bootstrap + 分片。
- P1：Q1 定稿，并按结果区数字准备 slides 的图 1（瀑布图）。

## 八、交稿纪律

- 每个人只改自己负责的实验脚本和 `results/` 下自己的文件，不碰别人的。
- 任何写进报告的数字，必须能在 `results/` 里找到对应的 CSV，Q&A 时能现场打开。
- 报告正文只放 2 图 1 表：瀑布图、频率曲线、主表。其余进 slides 备用页。
