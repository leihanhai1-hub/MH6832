# MH6832 · OPHR 项目仓库

南洋理工大学 MH6832 Reinforcement Learning for Finance，Trimester 1 2026 小组项目。

**论文**：Chen, Z., Cai, X., Qin, M., & An, B. (2025). *OPHR: Mastering Volatility Trading with Multi-Agent Deep Reinforcement Learning*. NeurIPS 2025.

**组员**：WAN SSU-KAI / YANG YEQIN / LEI HANHAI / WANG JIACHONG

**关键日期**：Presentation 12 月 18 或 19 日（15 分钟含 Q&A）｜Report 提交 12 月 23 日 23:59，5 页上限

---

## 项目定位

我们不复现 OPHR，我们检验它。在论文官方发布的 91 天 BTC 样本上，把「OPHR 的超额收益」拆成三块——择时信号、对冲器池、切换频率，逐一量化，回答它到底赢在哪、在什么条件下还成立。

三个方向：

| 方向 | 问题 | 负责人 |
|---|---|---|
| 一 | 调仓频率值多少钱，最优频率随成本怎么移动 | P2 |
| 二 | 30 个对冲器的收益是否集中，路由是否必要 | P3 |
| 三 | 择时收益来自 RL 还是来自前视标签 | P4 |
| 叙事 | Q1 理解、Q2 问题陈述、统稿与 slides | P1 |

四个人的详细任务与提示词见 [`docs/MH6832_OPHR_共享进度.md`](docs/MH6832_OPHR_共享进度.md)。

## 目录

```
docs/       共享进度、执行方案、课程 guidelines 与报告模板
code/       我们的代码（不包含官方仓库）
results/    所有实验输出（CSV + PNG），报告里的每个数字都要能在这里找到
slides/     演示文稿
report/     LaTeX 报告
```

## 环境准备

需要先克隆官方代码（约 33 MB 数据，未放入本仓库）：

```bash
git clone https://github.com/Edwicn/OPHR-MasteringVolatilityTradingwithMultiAgentDeepReinforcementLearning.git OPHR_repo
```

安装依赖（不需要 torch，我们只跑评估）：

```bash
pip install pandas numpy polars pyarrow pyyaml matplotlib
```

设置官方仓库路径，二选一：

```powershell
setx OPHR_REPO "C:\path\to\OPHR_repo"      # 永久生效，需重开终端
$env:OPHR_REPO = "C:\path\to\OPHR_repo"    # 仅当前终端
```

## 怎么跑

```bash
cd code
python harness.py        # 单次全窗口回测约 30 秒，打印 1x/2x/5x/10x 费率下的指标
python scan_freq.py      # 方向一：调仓频率 × 费率扫描，输出到 results/
```

在其他脚本里复用共享口径：

```python
from harness import run_strategy, adjust_for_fee, metrics

r = run_strategy(signal="oracle", hedge_threshold=0.1, hedge_every_h=24)
# signal: oracle（含未来信息的上界）/ rule（无前视）/ long / short
print(metrics(r["net_value"]))
```

## 口径约定（必须遵守）

1. 测试窗口固定 2024-01-02 00:00 至 2024-03-31 23:00，不切分、不改动。
2. 指标唯一来源为 `code/harness.py` 的 `metrics()`，不要另写一套。
3. 初始资金 `initial_capital = 10`，报告前归一化。
4. 结果写入 `results/{实验名}.csv`，字段固定为 `config, sharpe, mdd, total_return, turnover, n_hedge`。
5. 所有结论加限定语「在论文发布的 91 天 BTC 样本内」，不与原文报告的绝对值比较——我们没有 2019–2022 训练数据，也没有 Deep Hedger 权重。
6. 结论写成「X 在 Y 条件下成立、在 Z 条件下失效」，不写「我们提升了 2%」。

## 已确认的数据事实

| 项目 | 核实结果 |
|---|---|
| 数据范围 | 仅 BTC，2024-01-01 至 2024-03-31，91 天、2184 小时步，无 ETH |
| 期权链 | 每小时一个快照，每天约 106 合约，每个日文件仅 1 个到期日 |
| 未来标签 | 末 6 列 `volatility_next_3/6/9/12/18/24h`，已排除在特征之外 |
| Deep Hedger | 配置引用 10 个 `models/*.pt`，仓库无 `models` 目录，HR-Agent 无法原样运行 |
| 训练数据 | 论文使用的 2019–2022 未发布；91 天仅 6.5 个不重叠 episode |
| 费率设定 | 期权 0.03%/张、永续 0、第二腿免费（Deribit） |
| 永续手续费 | 代码中恒为 0（`PerpetualPosition.trade` 里 `self.fee = Decimal(0)`） |

## 协作方式

- 每人只改自己负责的脚本和自己名下的 `results/` 文件，不要改动他人文件。
- 提交信息写清楚做了什么，例如 `P3: 30 个对冲器全窗口扫描结果`。
- 报告正文只放 2 图 1 表：瀑布图、频率曲线、主表；其余进 slides 备用页。
- 任何写进报告的数字，都必须能在 `results/` 找到对应 CSV，Q&A 时能现场打开。
