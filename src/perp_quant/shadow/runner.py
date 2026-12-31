"""Keyless Binance Mainnet Shadow Runner.

Streams/polls REAL Binance USD-M Futures Mainnet public klines, mark prices, funding rates,
and live top-of-book bid/ask spreads (ZERO API key required, $0 at risk). Simulates fills,
funding settlement, rolling volatility-targeted leverage, DriftMonitor decay checks, and
exports expected_positions.json for standalone Watchdog compatibility.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from pydantic import BaseModel, Field

from perp_quant.backtest.engine import (
    _normalize_dollar_neutral_weights,
    build_pit_tradable_mask,
    compute_causal_asset_vols,
    compute_sleeve_neutral_weights,
    eval_multi_sleeve_scores,
)
from perp_quant.config import ConstitutionConfig, VenueConfig
from perp_quant.data.ingestors.binance import BINANCE_FAPI_BASE, INTERVAL_MS, BinanceFuturesIngestor
from perp_quant.data.schema import PerpPanel
from perp_quant.dsl.validator import required_warmup_bars_for_sleeves
from perp_quant.watchdog.drift_monitor import DriftMonitor


class BinancePublicBookClient:
    """Public Binance USD-M Futures top-of-book quote client (no API key required)."""

    def __init__(
        self,
        base_url: str = BINANCE_FAPI_BASE,
        timeout: float = 10.0,
        client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = client

    def fetch_book_tickers(self, symbols: list[str] | None = None) -> dict[str, tuple[float, float]]:
        """Return {symbol: (bid_price, ask_price)} from public /fapi/v1/ticker/bookTicker."""
        if self._client is not None:
            resp = self._client.get(f"{self.base_url}/fapi/v1/ticker/bookTicker", timeout=self.timeout)
            resp.raise_for_status()
            rows = resp.json()
        else:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(f"{self.base_url}/fapi/v1/ticker/bookTicker")
                resp.raise_for_status()
                rows = resp.json()

        wanted = set(symbols) if symbols is not None else None
        out: dict[str, tuple[float, float]] = {}
        for row in rows:
            sym = row.get("symbol", "")
            if wanted is not None and sym not in wanted:
                continue
            bid = float(row.get("bidPrice", 0.0) or 0.0)
            ask = float(row.get("askPrice", 0.0) or 0.0)
            if bid > 0.0 and ask >= bid:
                out[sym] = (bid, ask)
        return out

    def fetch_premium_index(
        self, symbols: list[str] | None = None
    ) -> dict[str, tuple[float, float, float]]:
        """Return {symbol: (last_funding_rate, mark_price, index_price)} from /fapi/v1/premiumIndex."""
        if self._client is not None:
            resp = self._client.get(f"{self.base_url}/fapi/v1/premiumIndex", timeout=self.timeout)
            resp.raise_for_status()
            rows = resp.json()
        else:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(f"{self.base_url}/fapi/v1/premiumIndex")
                resp.raise_for_status()
                rows = resp.json()

        wanted = set(symbols) if symbols is not None else None
        if isinstance(rows, dict):
            rows = [rows]
        out: dict[str, tuple[float, float, float]] = {}
        for row in rows:
            sym = row.get("symbol", "")
            if wanted is not None and sym not in wanted:
                continue
            fr = float(row.get("lastFundingRate", 0.0) or 0.0)
            mark_px = float(row.get("markPrice", 0.0) or 0.0)
            index_px = float(row.get("indexPrice", 0.0) or 0.0)
            out[sym] = (fr, mark_px, index_px)
        return out


class ShadowState(BaseModel):
    strategy_name: str
    factor_expression: str
    symbols: list[str]
    asset_classes: dict[str, str] = Field(default_factory=dict)
    sleeve_factors: dict[str, str] = Field(default_factory=dict)
    universe_mode: str = "static"
    initial_capital: float
    equity: float
    high_water_mark: float
    positions: dict[str, float] = Field(default_factory=dict)  # symbol -> qty (+long, -short)
    last_close_prices: dict[str, float] = Field(default_factory=dict)
    last_bar_ts_ms: int | None = None
    bar_count: int = 0
    total_funding_pnl: float = 0.0
    total_cost_usd: float = 0.0
    realized_slippage_bps: list[float] = Field(default_factory=list)
    bar_returns: list[float] = Field(default_factory=list)
    unit_port_returns: list[float] = Field(default_factory=list)
    last_unit_weights: dict[str, float] = Field(default_factory=dict)
    last_leverage: float = 1.0
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class ShadowTickReport(BaseModel):
    status: str  # "stepped" | "noop_same_bar" | "insufficient_warmup"
    bar_ts_ms: int | None
    bar_iso: str | None
    equity: float
    bar_return: float
    funding_pnl: float
    execution_cost_usd: float
    avg_spread_bps: float
    turnover: float
    gross_leverage: float
    n_positions: int
    rebalanced: bool
    drift_action: str
    drift_reason: str
    replayed_bars: int = 0


class MainnetShadowRunner:
    """Runs a strategy continuously against live public Binance Mainnet data with zero capital at risk."""

    def __init__(
        self,
        strategy_name: str,
        factor_expression: str,
        symbols: list[str] | None = None,
        constitution: ConstitutionConfig = None,  # type: ignore[assignment]
        venue_cfg: VenueConfig = None,  # type: ignore[assignment]
        shadow_dir: Path | str = "./shadow_runs/default",
        certified_sharpe: float = 1.5,
        initial_capital: float = 100_000.0,
        expected_positions_path: Path | str | None = None,
        lookback_bars: int = 192,
        top_n: int | None = None,
        tradfi_n: int | None = None,
        crypto_n: int | None = None,
        asset_classes: dict[str, str] | None = None,
        sleeve_factors: dict[str, str] | None = None,
        volume_window_days: int = 14,
        hysteresis_buffer: int = 5,
        min_order_notional_usd: float = 5.0,
        ingestor: BinanceFuturesIngestor | None = None,
        book_client: BinancePublicBookClient | None = None,
    ):
        multi_total = (tradfi_n or 0) + (crypto_n or 0)
        if not symbols and (top_n is None or top_n < 4) and multi_total < 4:
            raise ValueError("Provide either non-empty symbols, top_n >= 4, or tradfi_n + crypto_n >= 4")
        self.strategy_name = strategy_name
        self.factor_expression = factor_expression
        self.top_n = top_n
        self.tradfi_n = tradfi_n
        self.crypto_n = crypto_n
        self._initial_asset_classes = dict(asset_classes or {})
        self.sleeve_factors = dict(constitution.portfolio.sleeve_factors)
        if sleeve_factors:
            self.sleeve_factors.update(sleeve_factors)
        self.volume_window_days = volume_window_days
        self.hysteresis_buffer = hysteresis_buffer
        self.min_order_notional_usd = float(min_order_notional_usd)
        self.symbols = [s.upper() for s in (symbols or [])]
        self.constitution = constitution
        self.venue_cfg = venue_cfg
        self.shadow_dir = Path(shadow_dir)
        self.shadow_dir.mkdir(parents=True, exist_ok=True)
        self.certified_sharpe = certified_sharpe
        self.initial_capital = initial_capital
        self.expected_positions_path = Path(expected_positions_path) if expected_positions_path else None
        self.min_warmup_bars = required_warmup_bars_for_sleeves(
            factor_expression, self.sleeve_factors, min_floor=8
        )
        self.lookback_bars = max(lookback_bars, self.min_warmup_bars + 8)

        self.ingestor = ingestor or BinanceFuturesIngestor()
        self.book_client = book_client or BinancePublicBookClient()
        self.drift_monitor = DriftMonitor(
            bars_per_year=constitution.bars_per_year,
            min_bars=30,
            tickets_dir=self.shadow_dir / "drift_tickets",
        )

        self.state_path = self.shadow_dir / "shadow_state.json"
        self.fills_path = self.shadow_dir / "shadow_fills.jsonl"
        self.equity_path = self.shadow_dir / "shadow_equity.jsonl"

    def _load_or_init_state(self) -> ShadowState:
        if self.state_path.exists():
            return ShadowState.model_validate_json(self.state_path.read_text(encoding="utf-8"))
        if self.tradfi_n is not None or self.crypto_n is not None:
            mode = f"tradfi_{self.tradfi_n or 0}_crypto_{self.crypto_n or 0}"
        elif self.top_n is not None:
            mode = f"top_{self.top_n}"
        else:
            mode = "static"
        return ShadowState(
            strategy_name=self.strategy_name,
            factor_expression=self.factor_expression,
            symbols=self.symbols,
            asset_classes=dict(self._initial_asset_classes),
            sleeve_factors=dict(self.sleeve_factors),
            universe_mode=mode,
            initial_capital=self.initial_capital,
            equity=self.initial_capital,
            high_water_mark=self.initial_capital,
        )

    def _save_state(self, state: ShadowState) -> None:
        state.updated_at = datetime.now(UTC).isoformat()
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _append_jsonl(self, path: Path, payload: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, sort_keys=True) + "\n")

    def _export_expected_positions(self, state: ShadowState) -> None:
        if self.expected_positions_path is None:
            return
        self.expected_positions_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "venue": "BINANCE",
            "mode": "mainnet_shadow",
            "universe_mode": state.universe_mode,
            "sleeve_weights": dict(self.constitution.portfolio.sleeve_weights),
            "sleeve_factors": dict(self.sleeve_factors),
            "asset_classes": {
                sym: state.asset_classes.get(sym, "crypto")
                for sym in state.positions
            },
            "strategy_name": state.strategy_name,
            "factor_expression": state.factor_expression,
            "leverage": state.last_leverage,
            "positions": state.positions,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        tmp = self.expected_positions_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.expected_positions_path)

    def _fetch_closed_panel(self, fetch_symbols: list[str]) -> PerpPanel:
        interval = self.constitution.bar_interval
        step_ms = INTERVAL_MS[interval]
        limit = min(max(self.lookback_bars + 2, 20), 500)
        df = self.ingestor.fetch_universe(symbols=fetch_symbols, interval=interval, limit=limit)
        panel = PerpPanel.from_polars(df)
        # Drop the latest bar if it is still open (open_ts + step_ms > now_ms)
        now_ms = int(datetime.now(UTC).timestamp() * 1000)
        if panel.n_bars > 1 and int(panel.timestamps[-1]) + step_ms > now_ms:
            panel = panel.slice_bars(0, panel.n_bars - 1)
        return panel

    def _compute_spread_bps(
        self,
        book: dict[str, tuple[float, float]],
    ) -> tuple[dict[str, float], float]:
        half_spreads: dict[str, float] = {}
        for sym, (bid, ask) in book.items():
            mid = 0.5 * (bid + ask)
            if mid > 0:
                half_spreads[sym] = (ask - bid) / (2.0 * mid) * 10_000.0
        avg_full_spread = (
            float(np.mean([2.0 * v for v in half_spreads.values()]))
            if half_spreads
            else float(self.venue_cfg.slippage_bps)
        )
        return half_spreads, avg_full_spread

    def step_once(self, panel_override: PerpPanel | None = None) -> ShadowTickReport:
        state = self._load_or_init_state()
        if panel_override is None and state.last_bar_ts_ms is not None:
            step_ms = INTERVAL_MS[self.constitution.bar_interval]
            now_ms = int(datetime.now(UTC).timestamp() * 1000)
            if now_ms < state.last_bar_ts_ms + 2 * step_ms + 5_000:
                return ShadowTickReport(
                    status="noop_same_bar",
                    bar_ts_ms=state.last_bar_ts_ms,
                    bar_iso=datetime.fromtimestamp(state.last_bar_ts_ms / 1000.0, tz=UTC).isoformat(),
                    equity=state.equity,
                    bar_return=0.0,
                    funding_pnl=0.0,
                    execution_cost_usd=0.0,
                    avg_spread_bps=0.0,
                    turnover=0.0,
                    gross_leverage=state.last_leverage,
                    n_positions=sum(1 for q in state.positions.values() if abs(q) > 0),
                    rebalanced=False,
                    drift_action="KEEP",
                    drift_reason="Waiting for next closed bar",
                )
        if panel_override is None:
            if self.tradfi_n is not None or self.crypto_n is not None:
                step_ms = INTERVAL_MS[self.constitution.bar_interval]
                rebal_every = self.constitution.portfolio.rebalance_every_bars
                now_ms = int(datetime.now(UTC).timestamp() * 1000)
                multi_bar_gap = (
                    state.last_bar_ts_ms is not None
                    and (now_ms - state.last_bar_ts_ms) >= 2 * step_ms
                )
                needs_refresh = (
                    not state.symbols
                    or (state.bar_count % rebal_every == 0)
                    or multi_bar_gap
                )
                if needs_refresh:
                    inc_tradfi = [s for s in state.symbols if state.asset_classes.get(s) == "tradfi"]
                    inc_crypto = [s for s in state.symbols if state.asset_classes.get(s) == "crypto"]
                    active_universe, cls_map = self.ingestor.fetch_multi_asset_universe(
                        tradfi_n=self.tradfi_n or 0,
                        crypto_n=self.crypto_n or 0,
                        min_24h_quote_volume_usd=self.constitution.universe.min_24h_quote_volume_usd,
                        min_age_ms=self.min_warmup_bars * step_ms,
                        volume_window_days=self.volume_window_days,
                        incumbent_tradfi=inc_tradfi or None,
                        incumbent_crypto=inc_crypto or None,
                        hysteresis_buffer=self.hysteresis_buffer,
                    )
                    self.symbols = active_universe
                    state.symbols = active_universe
                    state.asset_classes.update(cls_map)
                else:
                    active_universe = list(state.symbols)
                    self.symbols = active_universe
                state.universe_mode = f"tradfi_{self.tradfi_n or 0}_crypto_{self.crypto_n or 0}"
            elif self.top_n is not None:
                step_ms = INTERVAL_MS[self.constitution.bar_interval]
                rebal_every = self.constitution.portfolio.rebalance_every_bars
                now_ms = int(datetime.now(UTC).timestamp() * 1000)
                multi_bar_gap = (
                    state.last_bar_ts_ms is not None
                    and (now_ms - state.last_bar_ts_ms) >= 2 * step_ms
                )
                needs_refresh = (
                    not state.symbols
                    or (state.bar_count % rebal_every == 0)
                    or multi_bar_gap
                )
                if needs_refresh:
                    active_universe = self.ingestor.fetch_top_volume_symbols(
                        top_n=self.top_n,
                        min_24h_quote_volume_usd=self.constitution.universe.min_24h_quote_volume_usd,
                        min_age_ms=self.min_warmup_bars * step_ms,
                        volume_window_days=self.volume_window_days,
                        incumbents=state.symbols if state.symbols else None,
                        hysteresis_buffer=self.hysteresis_buffer,
                    )
                    self.symbols = active_universe
                    state.symbols = active_universe
                else:
                    active_universe = list(state.symbols)
                    self.symbols = active_universe
                state.universe_mode = f"top_{self.top_n}"
            else:
                active_universe = list(self.symbols)
            fetch_symbols = sorted(set(active_universe) | set(state.positions.keys()))
            panel = self._fetch_closed_panel(fetch_symbols)
        else:
            panel = panel_override
            active_universe = list(self.symbols) if self.symbols else list(panel.symbols)
            fetch_symbols = sorted(set(active_universe) | set(state.positions.keys()) | set(panel.symbols))
        if panel.n_bars == 0:
            return ShadowTickReport(
                status="insufficient_warmup",
                bar_ts_ms=state.last_bar_ts_ms,
                bar_iso=None,
                equity=state.equity,
                bar_return=0.0,
                funding_pnl=0.0,
                execution_cost_usd=0.0,
                avg_spread_bps=0.0,
                turnover=0.0,
                gross_leverage=0.0,
                n_positions=len(state.positions),
                rebalanced=False,
                drift_action="KEEP",
                drift_reason="Empty panel returned",
            )

        latest_ts = int(panel.timestamps[-1])
        bar_iso = datetime.fromtimestamp(latest_ts / 1000.0, tz=UTC).isoformat()

        if state.last_bar_ts_ms is None:
            target_indices = [panel.n_bars - 1]
        else:
            target_indices = [i for i in range(panel.n_bars) if int(panel.timestamps[i]) > state.last_bar_ts_ms]

        if not target_indices:
            return ShadowTickReport(
                status="noop_same_bar",
                bar_ts_ms=latest_ts,
                bar_iso=bar_iso,
                equity=state.equity,
                bar_return=0.0,
                funding_pnl=0.0,
                execution_cost_usd=0.0,
                avg_spread_bps=0.0,
                turnover=0.0,
                gross_leverage=state.last_leverage,
                n_positions=sum(1 for q in state.positions.values() if abs(q) > 0),
                rebalanced=False,
                drift_action="KEEP",
                drift_reason="No newly closed bar since last shadow step",
                replayed_bars=0,
            )

        book = self.book_client.fetch_book_tickers(fetch_symbols)
        half_spreads_bps, avg_spread_bps = self._compute_spread_bps(book)

        premium_index: dict[str, tuple[float, float, float]] = {}
        if self.constitution.portfolio.max_abs_funding_rate is not None and hasattr(
            self.book_client, "fetch_premium_index"
        ):
            try:
                premium_index = self.book_client.fetch_premium_index(fetch_symbols)
            except Exception:
                premium_index = {}

        last_report: ShadowTickReport | None = None
        last_idx = target_indices[-1]
        for idx in target_indices:
            sub_panel = panel if idx == panel.n_bars - 1 else panel.slice_bars(0, idx + 1)
            # Only apply live premium_index snapshot to the latest closed bar, never historical replay bars.
            live_pi = premium_index if idx == last_idx else None
            last_report = self._process_bar(
                state=state,
                panel=sub_panel,
                active_universe=active_universe,
                fetch_symbols=fetch_symbols,
                half_spreads_bps=half_spreads_bps,
                avg_spread_bps=avg_spread_bps,
                premium_index=live_pi,
            )
        assert last_report is not None
        return last_report.model_copy(update={"replayed_bars": len(target_indices)})

    def _process_bar(
        self,
        state: ShadowState,
        panel: PerpPanel,
        active_universe: list[str],
        fetch_symbols: list[str],
        half_spreads_bps: dict[str, float],
        avg_spread_bps: float,
        premium_index: dict[str, tuple[float, float, float]] | None = None,
    ) -> ShadowTickReport:
        latest_ts = int(panel.timestamps[-1])
        bar_iso = datetime.fromtimestamp(latest_ts / 1000.0, tz=UTC).isoformat()

        # Mark existing positions to latest close and settle real funding
        sym_to_j = {s: j for j, s in enumerate(panel.symbols)}
        start_equity = state.equity
        mtm_pnl = 0.0
        funding_pnl_usd = 0.0
        cur_close_map: dict[str, float] = {}
        cur_mark_map: dict[str, float] = {}
        for sym in fetch_symbols:
            j = sym_to_j.get(sym)
            if j is None:
                continue
            c_px = float(panel.close[-1, j])
            m_px = float(panel.mark_price[-1, j])
            fr = float(panel.funding_rate[-1, j])
            if np.isfinite(c_px) and c_px > 0:
                cur_close_map[sym] = c_px
            if np.isfinite(m_px) and m_px > 0:
                cur_mark_map[sym] = m_px
            elif sym in cur_close_map:
                cur_mark_map[sym] = cur_close_map[sym]

            qty = state.positions.get(sym, 0.0)
            prev_px = state.last_close_prices.get(sym)
            if abs(qty) > 0 and prev_px is not None and sym in cur_close_map:
                mtm_pnl += qty * (cur_close_map[sym] - prev_px)
            if abs(qty) > 0 and np.isfinite(fr) and fr != 0.0 and sym in cur_mark_map:
                # Positive funding: longs pay shorts
                funding_pnl_usd += -qty * cur_mark_map[sym] * fr

        # Update lagged unit-portfolio return for rolling vol-targeting
        if state.last_unit_weights and state.last_close_prices:
            unit_r = 0.0
            for sym, uw in state.last_unit_weights.items():
                prev_px = state.last_close_prices.get(sym)
                cur_px = cur_close_map.get(sym)
                if prev_px and prev_px > 0 and cur_px:
                    unit_r += uw * (cur_px / prev_px - 1.0)
            state.unit_port_returns.append(float(unit_r))
            if len(state.unit_port_returns) > max(self.constitution.portfolio.vol_lookback_bars, 12):
                state.unit_port_returns = state.unit_port_returns[
                    -max(self.constitution.portfolio.vol_lookback_bars, 12) :
                ]

        state.equity = max(0.0, state.equity + mtm_pnl + funding_pnl_usd)
        state.total_funding_pnl += funding_pnl_usd

        # Live extreme funding rate & basis guard (e.g. ex-dividend / market-closure spikes)
        funding_blocked_syms: set[str] = set()
        max_fr = self.constitution.portfolio.max_abs_funding_rate
        if max_fr is not None and premium_index:
            basis_thresh = max(0.015, 3.0 * max_fr)
            for sym, (live_fr, mark_px, index_px) in premium_index.items():
                bad_funding = np.isfinite(live_fr) and abs(live_fr) > max_fr
                bad_basis = (
                    np.isfinite(mark_px)
                    and np.isfinite(index_px)
                    and index_px > 0.0
                    and abs(mark_px / index_px - 1.0) > basis_thresh
                )
                if bad_funding or bad_basis:
                    funding_blocked_syms.add(sym)

        # Rebalance check
        exec_cost_usd = 0.0
        turnover_frac = 0.0
        rebalanced = False
        rebal_every = self.constitution.portfolio.rebalance_every_bars
        can_eval = panel.n_bars >= self.min_warmup_bars
        enforce_neutral = (
            self.constitution.portfolio.portfolio_mode == "cross_sectional"
            and not any(m == "time_series" for m in self.constitution.portfolio.sleeve_modes.values())
        )

        if can_eval and (state.bar_count % rebal_every == 0):
            pit_mask = build_pit_tradable_mask(panel, self.constitution)
            active_set = set(active_universe)
            for j, sym in enumerate(panel.symbols):
                if sym not in active_set or sym in funding_blocked_syms:
                    pit_mask[-1, j] = False
            state.sleeve_factors = dict(self.sleeve_factors)
            scores = eval_multi_sleeve_scores(
                panel=panel,
                pit_mask=pit_mask,
                default_expr=self.factor_expression,
                asset_classes=state.asset_classes,
                sleeve_factors=self.sleeve_factors,
                max_ast_depth=self.constitution.dsl.max_ast_depth,
                max_ast_nodes=self.constitution.dsl.max_ast_nodes,
            )
            min_syms = min(self.constitution.universe.min_active_symbols, max(2, len(active_universe) - 1))
            asset_vols = (
                compute_causal_asset_vols(
                    panel.ret_1, lookback=self.constitution.portfolio.asset_vol_lookback_bars
                )[-1]
                if self.constitution.portfolio.weighting_scheme == "inverse_vol"
                else None
            )
            unit_w = compute_sleeve_neutral_weights(
                scores[-1],
                pit_mask[-1],
                symbols=panel.symbols,
                asset_classes=state.asset_classes,
                sleeve_weights=self.constitution.portfolio.sleeve_weights,
                quantile=self.constitution.portfolio.long_short_quantile,
                max_single_weight=self.constitution.portfolio.max_single_weight,
                min_active_symbols=min_syms,
                asset_vols=asset_vols,
                portfolio_mode=self.constitution.portfolio.portfolio_mode,
                sleeve_modes=self.constitution.portfolio.sleeve_modes,
            )

            if float(np.sum(np.abs(unit_w))) > 1e-9:
                state.last_unit_weights = {
                    panel.symbols[j]: float(unit_w[j])
                    for j in range(panel.n_symbols)
                    if abs(unit_w[j]) > 1e-12
                }
                target_bar_vol = self.constitution.portfolio.target_annual_vol / np.sqrt(
                    self.constitution.bars_per_year
                )
                if len(state.unit_port_returns) >= 3:
                    sigma = float(np.std(np.array(state.unit_port_returns, dtype=np.float64), ddof=1))
                    lev = (
                        float(np.clip(target_bar_vol / sigma, 0.0, self.constitution.portfolio.max_gross_leverage))
                        if sigma > 1e-8
                        else min(1.0, self.constitution.portfolio.max_gross_leverage)
                    )
                else:
                    lev = min(1.0, self.constitution.portfolio.max_gross_leverage)
                state.last_leverage = lev

                max_w = self.constitution.portfolio.max_single_weight
                target_w = np.clip(unit_w * lev, -max_w, max_w)
                if enforce_neutral:
                    pos_sum = float(np.sum(np.maximum(target_w, 0.0)))
                    neg_sum = float(np.sum(np.maximum(-target_w, 0.0)))
                    if pos_sum > 1e-12 and neg_sum > 1e-12:
                        leg = min(pos_sum, neg_sum)
                        target_w = np.where(target_w > 0, target_w * (leg / pos_sum), target_w * (leg / neg_sum))
                else:
                    max_lev = self.constitution.portfolio.max_gross_leverage
                    gross_after = float(np.sum(np.abs(target_w)))
                    if gross_after > max_lev and gross_after > 1e-12:
                        target_w = target_w * (max_lev / gross_after)

                new_positions: dict[str, float] = {}
                traded_notional = 0.0
                for j, sym in enumerate(panel.symbols):
                    if sym not in cur_close_map:
                        if sym in state.positions and abs(state.positions[sym]) > 0:
                            new_positions[sym] = state.positions[sym]
                        continue
                    px = cur_close_map[sym]
                    target_notional = float(target_w[j]) * state.equity
                    target_qty = target_notional / px
                    prev_qty = state.positions.get(sym, 0.0)
                    is_full_close = abs(target_qty) == 0.0 and abs(prev_qty) > 0.0
                    delta_qty = target_qty - prev_qty
                    notional_delta = abs(delta_qty) * px
                    if is_full_close or notional_delta >= self.min_order_notional_usd:
                        half_spread = half_spreads_bps.get(sym, self.venue_cfg.slippage_bps)
                        fill_cost_bps = self.venue_cfg.taker_fee_bps + half_spread
                        fill_cost = notional_delta * (fill_cost_bps / 10_000.0)
                        exec_cost_usd += fill_cost
                        traded_notional += notional_delta
                        state.realized_slippage_bps.append(float(half_spread))
                        self._append_jsonl(
                            self.fills_path,
                            {
                                "bar_ts_ms": latest_ts,
                                "bar_iso": bar_iso,
                                "symbol": sym,
                                "side": "BUY" if delta_qty > 0 else "SELL",
                                "delta_qty": delta_qty,
                                "price": px,
                                "notional_usd": notional_delta,
                                "taker_fee_bps": self.venue_cfg.taker_fee_bps,
                                "half_spread_bps": half_spread,
                                "cost_usd": fill_cost,
                                "reason": "funding_guard"
                                if (is_full_close and sym in funding_blocked_syms)
                                else "rebalance",
                            },
                        )
                    if abs(target_qty) * px >= self.min_order_notional_usd:
                        new_positions[sym] = target_qty

                # Preserve any held symbol absent from the panel snapshot altogether
                panel_sym_set = set(panel.symbols)
                for sym, qty in state.positions.items():
                    if sym not in panel_sym_set and abs(qty) > 0:
                        new_positions[sym] = qty

                state.positions = new_positions
                state.equity = max(0.0, state.equity - exec_cost_usd)
                state.total_cost_usd += exec_cost_usd
                turnover_frac = traded_notional / max(start_equity, 1e-9)
                rebalanced = True
                self._export_expected_positions(state)

        # Emergency pre-settlement flatten on non-rebalance bars if live funding/basis trips guard
        if not rebalanced and funding_blocked_syms:
            blocked_held = [
                sym for sym in list(state.positions.keys())
                if sym in funding_blocked_syms and abs(state.positions[sym]) > 0 and sym in cur_close_map
            ]
            if blocked_held:
                traded_notional = 0.0
                for sym in blocked_held:
                    prev_qty = state.positions.pop(sym)
                    px = cur_close_map[sym]
                    delta_qty = -prev_qty
                    notional_delta = abs(delta_qty) * px
                    half_spread = half_spreads_bps.get(sym, self.venue_cfg.slippage_bps)
                    fill_cost_bps = self.venue_cfg.taker_fee_bps + half_spread
                    fill_cost = notional_delta * (fill_cost_bps / 10_000.0)
                    exec_cost_usd += fill_cost
                    traded_notional += notional_delta
                    state.realized_slippage_bps.append(float(half_spread))
                    self._append_jsonl(
                        self.fills_path,
                        {
                            "bar_ts_ms": latest_ts,
                            "bar_iso": bar_iso,
                            "symbol": sym,
                            "side": "BUY" if delta_qty > 0 else "SELL",
                            "delta_qty": delta_qty,
                            "price": px,
                            "notional_usd": notional_delta,
                            "taker_fee_bps": self.venue_cfg.taker_fee_bps,
                            "half_spread_bps": half_spread,
                            "cost_usd": fill_cost,
                            "reason": "funding_guard",
                        },
                    )
                state.equity = max(0.0, state.equity - exec_cost_usd)
                state.total_cost_usd += exec_cost_usd
                turnover_frac += traded_notional / max(start_equity, 1e-9)
                self._export_expected_positions(state)

        bar_ret = (state.equity / start_equity - 1.0) if start_equity > 0 else 0.0
        state.bar_returns.append(float(bar_ret))
        state.high_water_mark = max(state.high_water_mark, state.equity)
        state.last_close_prices = cur_close_map
        state.last_bar_ts_ms = latest_ts
        state.bar_count += 1

        gross_notional = sum(
            abs(q) * cur_close_map.get(sym, state.last_close_prices.get(sym, 0.0))
            for sym, q in state.positions.items()
        )
        gross_lev = gross_notional / max(state.equity, 1e-9)

        realized_slip = (
            float(np.mean(state.realized_slippage_bps[-100:]))
            if state.realized_slippage_bps
            else self.venue_cfg.slippage_bps
        )
        drift = self.drift_monitor.evaluate(
            live_returns=np.array(state.bar_returns, dtype=np.float64),
            realized_slippage_bps=realized_slip,
            modeled_slippage_bps=self.venue_cfg.slippage_bps,
            strategy_name=state.strategy_name,
            expression=state.factor_expression,
            certified_sharpe=self.certified_sharpe,
        )

        self._save_state(state)
        report = ShadowTickReport(
            status="stepped" if can_eval else "insufficient_warmup",
            bar_ts_ms=latest_ts,
            bar_iso=bar_iso,
            equity=state.equity,
            bar_return=bar_ret,
            funding_pnl=funding_pnl_usd,
            execution_cost_usd=exec_cost_usd,
            avg_spread_bps=avg_spread_bps,
            turnover=turnover_frac,
            gross_leverage=gross_lev,
            n_positions=len(state.positions),
            rebalanced=rebalanced,
            drift_action=drift.action,
            drift_reason=drift.reason,
            replayed_bars=1,
        )
        self._append_jsonl(self.equity_path, report.model_dump())
        return report

    def run_forever(self, poll_interval_sec: int = 60, max_ticks: int | None = None) -> None:
        ticks = 0
        while max_ticks is None or ticks < max_ticks:
            now_iso = datetime.now(UTC).isoformat(timespec="seconds")
            try:
                report = self.step_once()
                if ticks == 0 or report.status != "noop_same_bar":
                    print(
                        f"[{now_iso}] status={report.status} bar={report.bar_iso} "
                        f"replayed={report.replayed_bars} equity={report.equity:.2f} "
                        f"pos={report.n_positions} rebalanced={report.rebalanced} "
                        f"spread_bps={report.avg_spread_bps:.2f} drift={report.drift_action}",
                        flush=True,
                    )
            except Exception as exc:
                print(
                    f"[{now_iso}] [ERROR] {type(exc).__name__}: {exc}",
                    flush=True,
                )
            ticks += 1
            if poll_interval_sec > 0 and (max_ticks is None or ticks < max_ticks):
                time.sleep(poll_interval_sec)
