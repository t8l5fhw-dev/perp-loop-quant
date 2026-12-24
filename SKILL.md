# Agent Skill: Keyless Quantitative Research Loop (`perp-loop-quant`)

This manual governs any coding agent (Antigravity, Claude Code, Codex, etc.) acting directly as the quantitative researcher inside `perp-loop-quant` **without requiring an external `OPENAI_API_KEY`**.

## Allowed Workflow

1. **Initialize a campaign** (freezes contract, verifies SHA-256 manifests, prints Discovery-only diagnostics):
   ```bash
   perp-quant init-campaign --data-dir ./data/binance_30_24m --campaign-dir ./campaigns/<id> --campaign-id <id>
   ```
2. **Propose and test one hypothesis at a time** (strictly evaluated on `discovery` only):
   ```bash
   perp-quant step-trial \
     --data-dir ./data/binance_30_24m \
     --campaign-dir ./campaigns/<id> \
     --name "<short_snake_name>" \
     --expr "<causal_dsl_expression>" \
     --hypothesis "<falsifiable_economic_hypothesis>" \
     --rationale "<market_microstructure_rationale>" \
     --json-out
   ```
   - Inspect exact gate diagnostics (`base_net_sharpe`, `elevated_net_sharpe`, `avg_turnover`, `funding_pnl`, `cost_total`, `btc_beta`, `weekly_bootstrap_lb_mean`, `btc_residual_lb_mean`, `max_single_regime_pnl_share`, `dsr_prob`, `regime_breakdown`).
   - Adapt the next wave of proposals from Discovery evidence and `campaign-status`.
   - Duplicate or near-duplicate AST tweaks are refused without consuming a scientific trial, and repeated tweaks still trip the deterministic `frustration` circuit breaker.
3. **Close Discovery and evaluate Validation**:
   ```bash
   perp-quant finalize-discovery --data-dir ./data/binance_30_24m --campaign-dir ./campaigns/<id>
   ```
   - Automatically computes CSCV/PBO, freezes the top `<= 3` shortlist, and evaluates on `validation` with Bonferroni-adjusted bootstrap alpha.
4. **Precision event-driven check** (only if a candidate survives Validation):
   ```bash
   perp-quant nautilus-verify --data-dir ./data/binance_30_24m --split validation --expr "<winner_expr>"
   ```

## Hard Prohibitions

- **NEVER** modify `config/constitution.yaml`, `config/gate.yaml`, `src/perp_quant/backtest/gates.py`, `src/perp_quant/backtest/engine.py`, or `src/perp_quant/watchdog/` during a research campaign.
- **NEVER** read, inspect, or evaluate `validation.parquet` or `holdout.parquet` directly.
- **NEVER** execute `perp-quant unlock-holdout` without explicit human sign-off (it irreversibly burns the one-use holdout).
- **NEVER** alter or truncate `ledger.jsonl`.

## Crypto Perpetual Research Heuristics

- Base cost is `8 bps` round-trip (`5 bps` taker + `3 bps` slippage) and the elevated gate tests **`16 bps` (2x)**. High-turnover 4h signals die on costs — smooth slow features (`ts_mean`/`decay_linear` over `18..120` bars) to keep `avg_turnover` low.
- Prefer economically distinct families before combining:
  - **Funding carry crowding reversal** (`funding_rate`, `ts_mean`, `ts_zscore`, `ts_rank`)
  - **Basis / premium mean reversion** (`basis`, `close - mark_price`)
  - **Risk-adjusted cross-sectional trend / momentum** (`ts_ret(close, w) / ts_std(ret_1, w)`)
  - **Defensive volatility / range anomaly** (`ts_std(ret_1, w)`, `(high - low) / close`)
  - **Volume-price flow confirmation or exhaustion** (`ts_corr(close, quote_volume, w)`)
- Use `cs_rank` to dampen extreme altcoin outliers and keep `|btc_beta| <= 0.25`.
- Remember DSR penalizes cumulative `n_trials`: spend every trial thoughtfully on genuinely distinct ideas.
