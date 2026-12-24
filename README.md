# perp-loop-quant

面向 **加密永续合约（Binance USD-M Futures & Hyperliquid）横截面市场中性多空因子** 的 **双速有界自主进化量化交易框架**（End-to-End MVP）。

本框架摒弃“让 LLM 在线直接吐信号 + 第二个 LLM 审回测 + 亏损直接往 `SKILL.md` 加死规矩”的脆弱做法，融合了：
- **Loop Engineering 外壳**：哈希链不可篡改账本（Trial Ledger）、确定性死循环熔断器（Circuit Breaker）、防状态腐化结构化经验库（Experience Memory）、`dot=True` 静态路径门禁（`gate.yaml`）。
- **防泄漏诚实统计裁判**：受限因果 DSL（结构性杜绝未来函数）、PIT 动态流动性池、精确资金费率结算、Mark Price 强平检查、2× 成本压力测试、BTC Beta 剥离与残差 Bootstrap 下界、多行情切片稳定性、Deflated Sharpe Ratio (DSR)、CSCV/PBO 以及 **原子收据锁死的一次性 Holdout**。
- **双引擎零偏移实盘闭环**：Polars/NumPy 向量化研发初筛 + **NautilusTrader (Rust 原生内核)** 事件驱动精测与实盘桥接 + **独立进程 Kill Switch 熔断守护进程** + **实盘衰减监控（DriftMonitor）自动派发新研发 Ticket**。

---

## 快速上手（离线完整跑通）

```bash
cd /home/antigravity/perp-loop-quant
source .venv/bin/activate

# 1. 生成包含熊市/震荡/牛市多周期、资金费率与植入真实横截面 Alpha 的合成永续合约数据
perp-quant init-synthetic --out ./data/binance_synth --venue BINANCE

# 2. 运行有界自主研发慢循环（Discovery -> Shortlist -> Validation，停在 holdout_ready）
perp-quant run-loop --data-dir ./data/binance_synth --campaign-dir ./campaigns/demo --venue BINANCE --proposer heuristic

# 3. 显式一次性解锁 Holdout（原子 fsync 写入收据，二次调用将被永久拒绝）
perp-quant unlock-holdout --data-dir ./data/binance_synth --campaign-dir ./campaigns/demo --venue BINANCE

# 4. 用真实 NautilusTrader BacktestEngine 对候选因子做事件驱动精测与 FundingRateUpdate 校验
perp-quant nautilus-verify --data-dir ./data/binance_synth --split validation \
  --expr "-cs_zscore(ts_mean(funding_rate, 6))" --venue BINANCE

# 5. 运行独立风控熔断守护进程（干跑单次巡检）
perp-quant run-watchdog --venue MOCK --dry-run --once
```

---

## 接入真实 LLM 提案者与公共行情

1. **拉取 Binance / Hyperliquid 公共永续合约数据（无需 API Key）**：
```bash
perp-quant ingest --venue BINANCE --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT --interval 4h --out ./data/binance_live
perp-quant ingest --venue HYPERLIQUID --symbols BTCUSDT,ETHUSDT,SOLUSDT --interval 4h --out ./data/hl_live
```

2. **使用 OpenAI 兼容 LLM 驱动研发循环**：
```bash
export OPENAI_API_KEY="your-key"
export LLM_BASE_URL="https://api.openai.com/v1"   # 可替换为任意兼容端点
export LLM_MODEL="gpt-4o-mini"
perp-quant run-loop --data-dir ./data/binance_live --campaign-dir ./campaigns/llm_run --venue BINANCE --proposer llm
```

3. **实盘风控守护进程（默认 testnet，凭证仅从环境变量读取）**：
- Binance Futures：`BINANCE_FUTURES_API_KEY`, `BINANCE_FUTURES_API_SECRET`
- Hyperliquid：`HYPERLIQUID_PRIVATE_KEY`, `HYPERLIQUID_ACCOUNT_ADDRESS`
- 可选告警 Webhook：`WATCHDOG_WEBHOOK_URL`

---

## 目录结构

```text
config/
  constitution.yaml          # 只读外循环宪法与门限契约
  gate.yaml                  # 静态路径禁用/白名单（dot=True）
  venues/binance_futures.yaml
  venues/hyperliquid.yaml
src/perp_quant/
  config.py                  # Pydantic 配置模型 + 哈希 + 路径门禁
  data/                      # PerpPanel, StageStore(一次性Holdout), 合成数据, Binance/HL 采集器
  dsl/                       # 严格因果算子注册表 + AST 安全验证与去重
  backtest/                  # 向量化永续引擎 + DSR/PBO/Bootstrap/Beta/Regime + 硬门限
  loop/                      # 哈希链账本 + 熔断器 + 经验库 + 提案者 + 研发循环编排
  nautilus/                  # NautilusTrader 策略 + BacktestEngine 精测 + 实盘配置构建
  watchdog/                  # 独立 REST Kill Switch 守护进程 + DriftMonitor
  cli.py                     # 统一 Typer CLI
tests/                       # 6 套完整自动化测试
```

## 运行测试

```bash
pytest -v
```
