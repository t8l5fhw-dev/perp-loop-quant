# perp-loop-quant

A **dual-loop bounded evolutionary quantitative trading framework** built for **Binance USD-M Perpetual Futures** cross-sectional market-neutral long/short factors.

Instead of letting an LLM emit live trades, grading backtests with another LLM, or blindly appending rules to a prompt file after every loss, `perp-loop-quant` separates **autonomous offline research (slow loop)** from **deterministic execution & risk control (fast loop)**:

- **Loop Engineering Shell**: tamper-evident hash-chained trial ledger (`ledger.jsonl`), deterministic circuit breaker separating operational errors from scientific refutations, pruned structured experience memory (`experience.json`), and dotfile-aware static path gate (`gate.yaml`).
- **Leakage-Safe Honest Evaluation**: strictly causal DSL (no negative lags, subscripts, attributes, or imports), canonical AST deduplication & novelty check, PIT universe alignment (pre-listing/delisted symbols stay masked as `is_listed=False`), exact 8h funding settlement, mark-price liquidation checks, 2× cost stress test, BTC-beta neutralization & residual bootstrap lower bound, regime concentration cap, Deflated Sharpe Ratio (DSR), CSCV/PBO, and an **atomic receipt-locked one-use holdout**.
- **Parity-Driven Live Execution & Risk**: shared causal DSL between the vectorized research engine and **NautilusTrader (Rust core)** event-driven execution (`market` or `post_only_ioc` mode, rolling volatility-targeted leverage, `TradingNode` testnet/live builder), paired with an **independent REST Kill Switch daemon** (reconciling `expected_positions.json` with Telegram/webhook alerts) and a **DriftMonitor** that retires decayed strategies and emits new R&D tickets.

> **Venue Scope**: Currently focused exclusively on **Binance USD-M Perpetual Futures**. Hyperliquid integration is intentionally deferred to the roadmap.

---

## Architecture

```mermaid
flowchart TD
    subgraph Outer["Human Architect (Outer Loop)"]
        Const["Read-only constitution.yaml & gate.yaml"]
        Approve["Human promotion sign-off"]
    end

    subgraph SlowLoop["Slow Loop: Bounded R&D (Hours / Days)"]
        Data["Binance Vision Archives + Paginated REST (PIT aligned)"]
        Prop["Proposer (Heuristic+Mutation or LLM)"]
        Audit["Isolated Semantic Auditor (Optional LLM)"]
        AST["Causal DSL Validator + Novelty Dedup"]
        Vec["Vectorized Perp Engine (Funding + Mark Liq + 2x Cost)"]
        Ledger["Hash-Chained Trial Ledger (DSR / CSCV PBO)"]
        Gates["Absolute Conjunction Gates (Discovery -> Shortlist -> Validation)"]
        Holdout["One-Use Holdout (Atomic fsync Receipt)"]
        Mem["Structured Experience Memory (Pruned)"]

        Data --> Vec
        Prop --> Audit --> AST --> Vec --> Ledger --> Gates
        Gates -- "Refuted / Prior" --> Mem
        Mem -. "Context" .-> Prop
        Gates -- "Shortlist <= 3" --> Holdout
    end

    subgraph FastLoop["Fast Loop: Zero-LLM Deterministic Live"]
        NT["NautilusTrader TradingNode (CrossSectionalPerpStrategy)"]
        State["Atomic expected_positions.json"]
        WD["Standalone KillSwitchDaemon (Direct Binance REST)"]
        Drift["DriftMonitor -> ResearchCampaignTicket"]

        NT --> State --> WD
        NT --> Drift
    end

    Const --> AST
    Const --> Gates
    Const --> WD
    Holdout -- "research_only finding" --> Approve --> NT
    Drift -. "RETIRE ticket" .-> Prop
```

---

## Quickstart

```bash
cd perp-loop-quant
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate
```

### 1. Fetch Real Multi-Month Binance USD-M Futures Data (No API Key Required)

Uses monthly **Binance Vision** archives with resumable local disk caching plus optional paginated REST tail:

```bash
perp-quant ingest-binance \
  --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT,DOGEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,SUIUSDT,LTCUSDT,AAVEUSDT \
  --start 2024-06 --end 2025-11 --interval 4h \
  --out ./data/binance_real --cache-dir ./data/.cache
```

Or generate a fast offline synthetic multi-regime dataset with planted cross-sectional alpha:

```bash
perp-quant init-synthetic --out ./data/binance_synth
```

### 2. Run the Bounded Research Loop

```bash
# Offline deterministic evolutionary proposer (25 hypotheses + AST window mutation)
perp-quant run-loop \
  --data-dir ./data/binance_real \
  --campaign-dir ./campaigns/demo \
  --proposer heuristic --auditor mock

# Or connect an OpenAI-compatible LLM proposer & isolated semantic auditor
export OPENAI_API_KEY="your-key"
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_MODEL="gpt-4o-mini"
perp-quant run-loop \
  --data-dir ./data/binance_real \
  --campaign-dir ./campaigns/llm_01 \
  --proposer llm --auditor llm

# Or run keyless with a coding agent acting as the researcher (see SKILL.md)
perp-quant init-campaign --data-dir ./data/binance_real --campaign-dir ./campaigns/agent_01
perp-quant step-trial --data-dir ./data/binance_real --campaign-dir ./campaigns/agent_01 \
  --name funding_carry_48 --expr "-cs_rank(ts_mean(funding_rate, 48))" \
  --hypothesis "Persistent high funding unwinds slowly" \
  --rationale "Low-turnover carry harvesting survives 2x taker costs" --json-out
perp-quant finalize-discovery --data-dir ./data/binance_real --campaign-dir ./campaigns/agent_01
```

### 3. Unlock the One-Use Holdout (Irreversible)

```bash
perp-quant unlock-holdout \
  --data-dir ./data/binance_real \
  --campaign-dir ./campaigns/demo
```

Running this a second time for the same campaign fails closed with `HoldoutAlreadySpentError`.

### 4. Precision Verification via NautilusTrader `BacktestEngine`

```bash
perp-quant nautilus-verify \
  --data-dir ./data/binance_real \
  --split validation \
  --expr "-cs_zscore(ts_mean(funding_rate, 6))" \
  --execution-mode market \
  --expected-positions ./runtime_state/expected_positions.json
```

### 5. Keyless Mainnet Shadow Mode (Zero API Key, \$0 Risk)

Run any factor continuously against **real Binance USD-M Futures Mainnet** public klines, funding rates, and top-of-book `bookTicker` spreads with zero capital at risk and no API key required:

```bash
# Single tick smoke test (automatically warms up required causal lookback via public REST)
perp-quant run-shadow \
  --name funding_carry_slow_72 \
  --expr "neg(cs_rank(ts_mean(funding_rate, 72)))" \
  --top-n 30 \
  --constitution config/prereg_daily_rebal.yaml \
  --shadow-dir ./shadow_runs/funding_carry_slow_72 \
  --expected-positions ./runtime_state/expected_positions.json \
  --once

# Continuous polling loop (idempotent per closed bar, exports DriftMonitor tickets & fills)
perp-quant run-shadow \
  --name funding_carry_slow_72 \
  --expr "neg(cs_rank(ts_mean(funding_rate, 72)))" \
  --top-n 30 \
  --constitution config/prereg_daily_rebal.yaml \
  --shadow-dir ./shadow_runs/funding_carry_slow_72 \
  --expected-positions ./runtime_state/expected_positions.json \
  --poll-sec 60
```

By default, `run-shadow` uses a **deterministic dynamic Top-30 liquid universe** (`--top-n 30`, no hand-picked coins): active ASCII USDT perpetuals excluding stablecoin bases, aged at least the factor's warmup window, filtered by `min_24h_quote_volume_usd`, ranked by **14-day median daily quote volume (`--vol-days 14`)**, and stabilized with **rank hysteresis (`--hysteresis 5`, keeping incumbents ranked `<= N + 5`)**. Universe refreshes run on startup, rebalance boundaries, and multi-bar catch-up wakes. Held symbols that rotate out of Top-N are still fetched, marked to market, and cleanly closed on rebalance.

For **Multi-Asset Perpetuals** (mixing Binance `TRADIFI_PERPETUAL` equity/ETF/commodity contracts such as `SPCXUSDT`, `NVDAUSDT`, `TSLAUSDT`, `QQQUSDT`, `XAUUSDT` with crypto majors using sleeve-neutral allocation so sleeves never cross-cancel directionally):

```bash
perp-quant run-shadow \
  --name risk_adj_mom_120 \
  --expr "cs_rank(ts_ret(close, 120) / (ts_std(ret_1, 120) + 0.005))" \
  --tradfi-n 20 --crypto-n 10 --vol-days 14 --hysteresis 5 \
  --constitution config/prereg_multi_asset.yaml \
  --shadow-dir ./shadow_runs/multi_asset_70_30 \
  --expected-positions ./runtime_state/expected_positions.json \
  --poll-sec 60
```

Live `CrossSectionalPerpStrategy` now also defaults to `lookback_bars=192`, gates evaluation on `required_warmup_bars(factor_expression)`, and warms up its rolling buffers from Binance public REST automatically inside `build_binance_trading_node(..., warmup=True)`.

### 6. Validate Live `TradingNodeConfig` & Standalone Watchdog

```bash
# Dry-run config validation (default: testnet=True)
perp-quant run-live \
  --expr "neg(cs_rank(ts_mean(funding_rate, 72)))" \
  --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT \
  --testnet --validate-only

# Standalone Kill Switch check (mock dry-run)
perp-quant run-watchdog \
  --venue MOCK --dry-run --once \
  --expected-positions ./runtime_state/expected_positions.json
```

---

## Empirical Benchmark (`prereg_daily_54m`, Real Binance 4h Bars, 30 Perps)

Pre-registered daily-rebalanced (`rebalance_every_bars: 6`) evaluation of `funding_carry_slow_72` (`neg(cs_rank(ts_mean(funding_rate, 72)))`) across `2022-06` to `2026-11`:

| Split | Period | Net PnL | Sharpe | 2× Cost Sharpe | Max DD | BTC Beta | DSR | Gate Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Discovery | `2022-06`..`2025-02` | +92.4% | +1.38 | +1.02 | 31.4% | -0.057 | 0.988 | PASS |
| Validation | `2025-02`..`2026-01` | +41.5% | +1.99 | +1.55 | 18.0% | -0.064 | 0.971 | PASS |
| One-Use Holdout | `2026-01`..`2026-11` | +28.7% | +1.38 | +0.93 | 12.4% | -0.119 | 0.906 | **REJECTED** |

Despite consistent positive risk-adjusted returns across all 4.5 years, the one-use Holdout formally stamped `rejected` (`execution_authorized: false`) solely because the weekly bootstrap lower bound (`-1.35e-6` per bar) and BTC-residual bootstrap lower bound (`-3.36e-5` per bar) fell narrowly below zero.

---

## Docker Deployment

For keyless Mainnet Shadow Mode (no `.env` or API keys required):

```bash
docker compose --profile shadow up -d shadow-runner
```

For live/testnet execution, copy `.env.example` to `.env`, fill in your Binance keys and alert webhooks, then:

```bash
docker compose --profile live up -d trading-node watchdog
```

The `trading-node` writes `expected_positions.json` into a shared volume mounted read-only by the independent `watchdog` container.

---

## Repository Layout

```text
config/
  constitution.yaml          # Read-only outer-loop contract & hard gates
  prereg_daily_rebal.yaml    # Pre-registered daily-rebalance constitution
  gate.yaml                  # Static path denylist/allowlist (dot=True)
  venues/binance_futures.yaml
src/perp_quant/
  config.py                  # Pydantic config models, contract hashing & path gate
  data/                      # PerpPanel, StageStore (one-use holdout), synthetic gen, Binance ingestor
  dsl/                       # Strictly causal operator registry, safe AST validator & warmup helper
  backtest/                  # Vectorized perp engine, DSR/PBO/Bootstrap/Beta/Regime & gates
  loop/                      # Hash-chained ledger, circuit breaker, experience memory, proposer, runner
  nautilus/                  # CrossSectionalPerpStrategy, REST warmup, BacktestEngine verifier, TradingNode
  shadow/                    # Keyless MainnetShadowRunner using real public klines/funding/bookTicker
  watchdog/                  # Independent Binance REST KillSwitchDaemon & DriftMonitor
  cli.py                     # Unified Typer CLI
tests/                       # Offline pytest suites
```

---

## Tests

```bash
pytest -v
```

---

## Roadmap

- **Current**: Binance USD-M Perpetual Futures (Vision archives + paginated REST, bounded R&D loop, NautilusTrader parity & testnet stack, standalone REST watchdog, Docker & CI).
- **Deferred**: Hyperliquid perpetual adapter & EIP-712 signed watchdog executor.
