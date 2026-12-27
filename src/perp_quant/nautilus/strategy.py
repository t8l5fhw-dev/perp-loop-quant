"""Event-driven NautilusTrader strategy executing the exact same causal DSL expression.

Features:
  - Multi-symbol bar synchronization (evaluates cross-section only when all active symbols arrive)
  - Rolling realized volatility-targeted leverage matching the vectorized engine
  - Execution modes: "market" (deterministic parity) and "post_only_ioc" (passive limit with 1-shot fallback)
  - Atomic expected_positions.json export for standalone Watchdog reconciliation
"""

from __future__ import annotations

import json
import os
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarSpecification, BarType, FundingRateUpdate
from nautilus_trader.model.enums import (
    AggregationSource,
    BarAggregation,
    OrderSide,
    PriceType,
    TimeInForce,
)
from nautilus_trader.model.events import OrderCanceled, OrderRejected
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId, Symbol, Venue
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.trading.strategy import Strategy

from perp_quant.backtest.engine import _normalize_dollar_neutral_weights, compute_causal_asset_vols
from perp_quant.data.schema import PerpPanel
from perp_quant.dsl.validator import compile_and_eval, required_warmup_bars


def make_instrument_id(symbol: str, venue: str = "BINANCE") -> InstrumentId:
    """Build normalized perpetual InstrumentId matching venue convention."""
    v = venue.upper()
    s = symbol.upper()
    if not s.endswith("-PERP"):
        s = f"{s}-PERP"
    return InstrumentId(Symbol(s), Venue(v))


def make_bar_spec(bar_step_minutes: int) -> BarSpecification:
    """Select the coarsest exact BarAggregation unit satisfying NautilusTrader step constraints."""
    if bar_step_minutes % 1440 == 0:
        return BarSpecification(
            step=bar_step_minutes // 1440,
            aggregation=BarAggregation.DAY,
            price_type=PriceType.LAST,
        )
    if bar_step_minutes % 60 == 0:
        return BarSpecification(
            step=bar_step_minutes // 60,
            aggregation=BarAggregation.HOUR,
            price_type=PriceType.LAST,
        )
    return BarSpecification(
        step=bar_step_minutes,
        aggregation=BarAggregation.MINUTE,
        price_type=PriceType.LAST,
    )


class CrossSectionalPerpConfig(StrategyConfig, frozen=True):
    venue: str = "BINANCE"
    symbols: tuple[str, ...] = ()
    bar_step_minutes: int = 240
    factor_expression: str = "-cs_zscore(ts_mean(funding_rate, 6))"
    rebalance_every_bars: int = 1
    target_annual_vol: float = 0.25
    max_gross_leverage: float = 2.0
    max_single_weight: float = 0.20
    long_short_quantile: float = 0.30
    vol_lookback_bars: int = 42
    weighting_scheme: str = "equal"
    asset_vol_lookback_bars: int = 42
    lookback_bars: int = 192
    max_ast_depth: int = 5
    max_ast_nodes: int = 25
    initial_capital: float = 100_000.0
    min_order_notional: float = 25.0
    execution_mode: str = "market"  # "market" | "post_only_ioc"
    expected_positions_path: str | None = None


class CrossSectionalPerpStrategy(Strategy):
    """Synchronizes multi-symbol bars & funding updates, evaluates causal DSL, and submits delta orders."""

    def __init__(self, config: CrossSectionalPerpConfig):
        super().__init__(config)
        self.cfg = config
        self.venue_obj = Venue(config.venue.upper())
        self.instrument_ids: list[InstrumentId] = [
            make_instrument_id(sym, config.venue) for sym in config.symbols
        ]
        self._id_to_idx: dict[InstrumentId, int] = {iid: i for i, iid in enumerate(self.instrument_ids)}
        self._bar_spec = make_bar_spec(config.bar_step_minutes)
        self._bar_types: list[BarType] = [
            BarType(iid, self._bar_spec, AggregationSource.EXTERNAL) for iid in self.instrument_ids
        ]

        n = len(self.instrument_ids)
        self._latest_funding: np.ndarray = np.zeros(n, dtype=np.float64)
        self._pending_bars: dict[int, dict[int, Bar]] = {}
        self._history_ts: deque[int] = deque(maxlen=config.lookback_bars)
        self._history_open: deque[np.ndarray] = deque(maxlen=config.lookback_bars)
        self._history_high: deque[np.ndarray] = deque(maxlen=config.lookback_bars)
        self._history_low: deque[np.ndarray] = deque(maxlen=config.lookback_bars)
        self._history_close: deque[np.ndarray] = deque(maxlen=config.lookback_bars)
        self._history_vol: deque[np.ndarray] = deque(maxlen=config.lookback_bars)
        self._history_funding: deque[np.ndarray] = deque(maxlen=config.lookback_bars)

        # Rolling realized volatility targeting state (matches vectorized engine)
        self._unit_port_returns: deque[float] = deque(maxlen=max(config.vol_lookback_bars, 12))
        self._last_unit_weights: np.ndarray | None = None
        self._last_close_row: np.ndarray | None = None
        self._last_leverage: float = 1.0

        # Track post-only orders for single-shot IOC/market fallback on reject/cancel
        self._post_only_pending: dict[ClientOrderId, tuple[InstrumentId, OrderSide, Quantity]] = {}
        self._fallback_used_count: int = 0

        self._min_warmup_bars: int = required_warmup_bars(config.factor_expression, min_floor=8)
        self._sync_bar_count: int = 0
        self.funding_updates_received: int = 0
        self.rebalance_count: int = 0
        self.bars_per_year: float = (365.0 * 24.0 * 60.0) / max(1.0, float(config.bar_step_minutes))

    def warmup_from_panel(self, panel: PerpPanel) -> int:
        """Pre-populate rolling causal buffers from historical closed bars before live streaming."""
        sub = panel.subset_symbols(list(self.cfg.symbols))
        sym_to_col = {s: idx for idx, s in enumerate(sub.symbols)}
        n_cfg = len(self.cfg.symbols)
        start = max(0, sub.n_bars - self.cfg.lookback_bars)

        self._history_ts.clear()
        self._history_open.clear()
        self._history_high.clear()
        self._history_low.clear()
        self._history_close.clear()
        self._history_vol.clear()
        self._history_funding.clear()

        def align_row(mat: np.ndarray, t: int, default: float = np.nan) -> np.ndarray:
            row = np.full(n_cfg, default, dtype=np.float64)
            for i, sym in enumerate(self.cfg.symbols):
                col = sym_to_col.get(sym)
                if col is not None:
                    row[i] = float(mat[t, col])
            return row

        warmed = 0
        for t in range(start, sub.n_bars):
            self._history_ts.append(int(sub.timestamps[t]))
            self._history_open.append(align_row(sub.open, t))
            self._history_high.append(align_row(sub.high, t))
            self._history_low.append(align_row(sub.low, t))
            c_row = align_row(sub.close, t)
            self._history_close.append(c_row)
            self._history_vol.append(align_row(sub.volume, t, default=0.0))
            f_row = align_row(sub.funding_rate, t, default=0.0)
            f_row = np.where(np.isfinite(f_row), f_row, 0.0)
            self._history_funding.append(f_row)
            self._latest_funding = f_row.copy()
            self._last_close_row = c_row.copy()
            warmed += 1

        self._sync_bar_count = warmed
        return warmed

    def on_start(self) -> None:
        for bt in self._bar_types:
            self.subscribe_bars(bt)
        for iid in self.instrument_ids:
            self.subscribe_funding_rates(iid)

    def on_funding_rate(self, funding_rate: FundingRateUpdate) -> None:
        idx = self._id_to_idx.get(funding_rate.instrument_id)
        if idx is not None:
            self._latest_funding[idx] = float(funding_rate.rate)
            self.funding_updates_received += 1

    def on_order_rejected(self, event: OrderRejected) -> None:
        self._maybe_fallback_post_only(event.client_order_id)

    def on_order_canceled(self, event: OrderCanceled) -> None:
        self._maybe_fallback_post_only(event.client_order_id)

    def _maybe_fallback_post_only(self, client_order_id: ClientOrderId) -> None:
        pending = self._post_only_pending.pop(client_order_id, None)
        if pending is None:
            return
        iid, side, qty = pending
        # Single-shot fallback to market order (no infinite resubmission loop)
        fallback = self.order_factory.market(
            instrument_id=iid,
            order_side=side,
            quantity=qty,
            time_in_force=TimeInForce.GTC,
        )
        self._fallback_used_count += 1
        self.submit_order(fallback)

    def on_bar(self, bar: Bar) -> None:
        iid = bar.bar_type.instrument_id
        idx = self._id_to_idx.get(iid)
        if idx is None:
            return
        ts_ns = int(bar.ts_event)
        bucket = self._pending_bars.setdefault(ts_ns, {})
        bucket[idx] = bar

        # Synchronize across all configured symbols before evaluating cross-sectional factor
        if len(bucket) < len(self.instrument_ids):
            return

        completed = self._pending_bars.pop(ts_ns)
        stale = [k for k in self._pending_bars if k < ts_ns]
        for k in stale:
            self._pending_bars.pop(k, None)

        n = len(self.instrument_ids)
        o_row = np.array([float(completed[i].open) for i in range(n)], dtype=np.float64)
        h_row = np.array([float(completed[i].high) for i in range(n)], dtype=np.float64)
        l_row = np.array([float(completed[i].low) for i in range(n)], dtype=np.float64)
        c_row = np.array([float(completed[i].close) for i in range(n)], dtype=np.float64)
        v_row = np.array([float(completed[i].volume) for i in range(n)], dtype=np.float64)
        f_row = self._latest_funding.copy()

        # Update lagged unit-portfolio return for causal vol-targeting
        if self._last_unit_weights is not None and self._last_close_row is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                r_bar = np.where(
                    np.isfinite(self._last_close_row) & (self._last_close_row > 0) & np.isfinite(c_row),
                    c_row / self._last_close_row - 1.0,
                    0.0,
                )
            self._unit_port_returns.append(float(np.dot(self._last_unit_weights, r_bar)))

        self._history_ts.append(ts_ns // 1_000_000)
        self._history_open.append(o_row)
        self._history_high.append(h_row)
        self._history_low.append(l_row)
        self._history_close.append(c_row)
        self._history_vol.append(v_row)
        self._history_funding.append(f_row)
        self._last_close_row = c_row.copy()
        self._sync_bar_count += 1

        if self._sync_bar_count < self._min_warmup_bars:
            return
        if (self._sync_bar_count - self._min_warmup_bars) % self.cfg.rebalance_every_bars != 0:
            return

        self._rebalance(c_row)

    def _build_panel_snapshot(self) -> PerpPanel:
        o_mat = np.vstack(list(self._history_open))
        h_mat = np.vstack(list(self._history_high))
        l_mat = np.vstack(list(self._history_low))
        c_mat = np.vstack(list(self._history_close))
        v_mat = np.vstack(list(self._history_vol))
        f_mat = np.vstack(list(self._history_funding))
        qv_mat = v_mat * c_mat
        ts_arr = np.array(list(self._history_ts), dtype=np.int64)
        listed = np.isfinite(c_mat) & (c_mat > 0)
        return PerpPanel(
            timestamps=ts_arr,
            symbols=list(self.cfg.symbols),
            open=o_mat,
            high=h_mat,
            low=l_mat,
            close=c_mat,
            mark_price=c_mat,
            mark_low=l_mat,
            mark_high=h_mat,
            volume=v_mat,
            quote_volume=qv_mat,
            funding_rate=f_mat,
            open_interest=qv_mat,
            basis=np.zeros_like(c_mat),
            is_listed=listed,
        )

    def _get_equity(self) -> float:
        account = self.portfolio.account(self.venue_obj)
        if account is not None:
            try:
                bal = account.balance_total()
                if bal is not None:
                    return max(0.0, float(bal))
            except Exception:
                pass
        return float(self.cfg.initial_capital)

    def _compute_leverage(self) -> float:
        target_bar_vol = self.cfg.target_annual_vol / np.sqrt(self.bars_per_year)
        if len(self._unit_port_returns) >= 3:
            sigma = float(np.std(np.array(self._unit_port_returns, dtype=np.float64), ddof=1))
            if sigma > 1e-8:
                return float(np.clip(target_bar_vol / sigma, 0.0, self.cfg.max_gross_leverage))
        return min(1.0, self.cfg.max_gross_leverage)

    def _export_expected_positions(self, target_qty_by_symbol: dict[str, float]) -> None:
        if not self.cfg.expected_positions_path:
            return
        target = Path(self.cfg.expected_positions_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "venue": self.cfg.venue,
            "factor_expression": self.cfg.factor_expression,
            "leverage": self._last_leverage,
            "positions": target_qty_by_symbol,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, target)

    def _rebalance(self, close_row: np.ndarray) -> None:
        panel = self._build_panel_snapshot()
        pit_mask = panel.is_listed
        scores = compile_and_eval(
            self.cfg.factor_expression,
            panel,
            pit_mask=pit_mask,
            max_ast_depth=self.cfg.max_ast_depth,
            max_ast_nodes=self.cfg.max_ast_nodes,
        )
        n = len(self.instrument_ids)
        asset_vols = (
            compute_causal_asset_vols(panel.ret_1, lookback=self.cfg.asset_vol_lookback_bars)[-1]
            if self.cfg.weighting_scheme == "inverse_vol"
            else None
        )
        unit_w = _normalize_dollar_neutral_weights(
            scores[-1],
            pit_mask[-1],
            quantile=self.cfg.long_short_quantile,
            max_single_weight=self.cfg.max_single_weight,
            min_active_symbols=min(2, n),
            asset_vols=asset_vols,
        )
        if float(np.sum(np.abs(unit_w))) < 1e-9:
            return

        self._last_unit_weights = unit_w.copy()
        lev = self._compute_leverage()
        self._last_leverage = lev

        target_w = np.clip(unit_w * lev, -self.cfg.max_single_weight, self.cfg.max_single_weight)
        pos_sum = float(np.sum(np.maximum(target_w, 0.0)))
        neg_sum = float(np.sum(np.maximum(-target_w, 0.0)))
        if pos_sum > 1e-12 and neg_sum > 1e-12:
            leg = min(pos_sum, neg_sum)
            target_w = np.where(target_w > 0, target_w * (leg / pos_sum), target_w * (leg / neg_sum))
        else:
            return

        equity = self._get_equity()
        if equity <= 0.0:
            return

        # Clear stale post-only tracking each rebalance cycle
        self._post_only_pending.clear()
        expected_map: dict[str, float] = {}
        submitted_any = False

        for i, iid in enumerate(self.instrument_ids):
            sym = self.cfg.symbols[i]
            price = float(close_row[i])
            if not np.isfinite(price) or price <= 0.0:
                continue

            instrument = self.cache.instrument(iid)
            if instrument is None:
                continue

            target_notional = float(target_w[i]) * equity
            size_prec = int(instrument.size_precision)
            target_qty = round(target_notional / price, size_prec)
            expected_map[sym] = target_qty

            net_pos = self.portfolio.net_position(iid)
            current_qty = float(net_pos) if net_pos is not None else 0.0
            delta_qty = target_qty - current_qty

            if abs(delta_qty) * price < self.cfg.min_order_notional:
                continue

            side = OrderSide.BUY if delta_qty > 0 else OrderSide.SELL
            qty_val = round(abs(delta_qty), size_prec)
            min_step = 10.0 ** (-size_prec)
            if qty_val < min_step:
                continue

            qty_obj = Quantity.from_str(f"{qty_val:.{size_prec}f}")
            if self.cfg.execution_mode == "post_only_ioc":
                price_prec = int(instrument.price_precision)
                tick = 10.0 ** (-price_prec)
                passive_px = price - tick if side == OrderSide.BUY else price + tick
                passive_px = max(tick, passive_px)
                px_obj = Price.from_str(f"{passive_px:.{price_prec}f}")
                order = self.order_factory.limit(
                    instrument_id=iid,
                    order_side=side,
                    quantity=qty_obj,
                    price=px_obj,
                    time_in_force=TimeInForce.GTC,
                    post_only=True,
                )
                self._post_only_pending[order.client_order_id] = (iid, side, qty_obj)
            else:
                order = self.order_factory.market(
                    instrument_id=iid,
                    order_side=side,
                    quantity=qty_obj,
                    time_in_force=TimeInForce.GTC,
                )

            self.submit_order(order)
            submitted_any = True

        self._export_expected_positions(expected_map)
        if submitted_any:
            self.rebalance_count += 1

    def on_stop(self) -> None:
        self._post_only_pending.clear()
        for iid in self.instrument_ids:
            self.cancel_all_orders(iid)
            self.close_all_positions(iid)
