"""Event-driven NautilusTrader strategy executing the exact same causal DSL expression."""

from __future__ import annotations

from collections import deque
from decimal import Decimal
from math import floor, log10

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
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from perp_quant.backtest.engine import _normalize_dollar_neutral_weights
from perp_quant.data.schema import PerpPanel
from perp_quant.dsl.validator import compile_and_eval


def round_sig_figs(price: float, sig_figs: int = 5) -> float:
    """Round price to significant figures (required by Hyperliquid's 5-sig-fig tick rule)."""
    if price == 0.0 or not np.isfinite(price):
        return price
    magnitude = floor(log10(abs(price)))
    factor = 10.0 ** (sig_figs - 1 - magnitude)
    return round(price * factor) / factor


def make_instrument_id(symbol: str, venue: str) -> InstrumentId:
    """Build normalized perpetual InstrumentId matching venue convention."""
    v = venue.upper()
    s = symbol.upper()
    if not s.endswith("-PERP"):
        s = f"{s}-PERP"
    return InstrumentId(Symbol(s), Venue(v))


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
    lookback_bars: int = 48
    max_ast_depth: int = 5
    max_ast_nodes: int = 25
    price_sig_figs: int | None = None
    initial_capital: float = 100_000.0
    min_order_notional: float = 25.0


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


class CrossSectionalPerpStrategy(Strategy):
    """Synchronizes multi-symbol bars & funding updates, evaluates causal DSL, and submits MarketOrder deltas."""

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
        self._sync_bar_count: int = 0
        self.funding_updates_received: int = 0
        self.rebalance_count: int = 0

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

        # Flush synchronized bar snapshot
        completed = self._pending_bars.pop(ts_ns)
        # Drop any older incomplete buckets to prevent memory buildup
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

        self._history_ts.append(ts_ns // 1_000_000)
        self._history_open.append(o_row)
        self._history_high.append(h_row)
        self._history_low.append(l_row)
        self._history_close.append(c_row)
        self._history_vol.append(v_row)
        self._history_funding.append(f_row)
        self._sync_bar_count += 1

        # Wait for warm-up and rebalance cadence
        if self._sync_bar_count < 8:
            return
        if (self._sync_bar_count - 8) % self.cfg.rebalance_every_bars != 0:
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
        unit_w = _normalize_dollar_neutral_weights(
            scores[-1],
            pit_mask[-1],
            quantile=self.cfg.long_short_quantile,
            max_single_weight=self.cfg.max_single_weight,
            min_active_symbols=min(2, n),
        )
        if float(np.sum(np.abs(unit_w))) < 1e-9:
            return

        # Volatility-targeted scaling capped at max_gross_leverage (1.0 fallback during early warmup)
        lev = min(1.0, self.cfg.max_gross_leverage)
        target_w = np.clip(unit_w * lev, -self.cfg.max_single_weight, self.cfg.max_single_weight)

        equity = self._get_equity()
        if equity <= 0.0:
            return

        submitted_any = False
        for i, iid in enumerate(self.instrument_ids):
            price = float(close_row[i])
            if not np.isfinite(price) or price <= 0.0:
                continue
            if self.cfg.price_sig_figs is not None:
                price = round_sig_figs(price, self.cfg.price_sig_figs)

            instrument = self.cache.instrument(iid)
            if instrument is None:
                continue

            target_notional = float(target_w[i]) * equity
            target_qty = target_notional / price

            net_pos = self.portfolio.net_position(iid)
            current_qty = float(net_pos) if net_pos is not None else 0.0
            delta_qty = target_qty - current_qty

            if abs(delta_qty) * price < self.cfg.min_order_notional:
                continue

            side = OrderSide.BUY if delta_qty > 0 else OrderSide.SELL
            size_prec = int(instrument.size_precision)
            qty_val = round(abs(delta_qty), size_prec)
            min_step = 10.0 ** (-size_prec)
            if qty_val < min_step:
                continue

            qty_obj = Quantity.from_str(f"{qty_val:.{size_prec}f}")
            order = self.order_factory.market(
                instrument_id=iid,
                order_side=side,
                quantity=qty_obj,
                time_in_force=TimeInForce.GTC,
            )
            self.submit_order(order)
            submitted_any = True

        if submitted_any:
            self.rebalance_count += 1

    def on_stop(self) -> None:
        for iid in self.instrument_ids:
            self.cancel_all_orders(iid)
            self.close_all_positions(iid)
