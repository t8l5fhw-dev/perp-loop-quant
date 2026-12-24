"""NautilusTrader BacktestEngine precision verification runner & parity report."""

from __future__ import annotations

from decimal import Decimal
from math import floor, log10

import numpy as np
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.currencies import USDT
from nautilus_trader.model.data import Bar, BarSpecification, BarType, FundingRateUpdate
from nautilus_trader.model.enums import AccountType, AggregationSource, BarAggregation, OmsType, PriceType
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Currency, Money, Price, Quantity
from pydantic import BaseModel

from perp_quant.backtest.engine import build_pit_tradable_mask, run_cross_sectional_backtest
from perp_quant.config import ConstitutionConfig, VenueConfig
from perp_quant.data.schema import PerpPanel
from perp_quant.dsl.validator import compile_and_eval
from perp_quant.nautilus.strategy import (
    CrossSectionalPerpConfig,
    CrossSectionalPerpStrategy,
    make_bar_spec,
    make_instrument_id,
    round_sig_figs,
)


class ParityReport(BaseModel):
    venue: str
    factor_expression: str
    n_symbols: int
    n_bars: int
    initial_capital: float
    ending_equity: float
    nautilus_total_pnl: float
    nautilus_total_return: float
    nautilus_order_count: int
    nautilus_fill_count: int
    funding_updates_received: int
    rebalance_count: int
    vectorized_total_return: float
    direction_agreement: bool
    status: str  # "ok" | "warning"


def _infer_price_precision(median_price: float) -> int:
    if median_price >= 1000:
        return 2
    if median_price >= 10:
        return 3
    if median_price >= 1:
        return 4
    return 5


def _infer_size_precision(median_price: float) -> int:
    if median_price >= 1000:
        return 3
    if median_price >= 10:
        return 2
    return 1


def _build_perp_instrument(
    symbol: str,
    venue_cfg: VenueConfig,
    median_price: float,
    ts_ns: int,
) -> CryptoPerpetual:
    iid = make_instrument_id(symbol, venue_cfg.name)
    base_code = symbol.upper().replace("USDT", "").replace("USDC", "").replace("USD", "") or "COIN"
    base_ccy = Currency.from_str(base_code)
    price_prec = _infer_price_precision(median_price)
    size_prec = _infer_size_precision(median_price)
    p_inc = Price.from_str(f"{10.0 ** (-price_prec):.{price_prec}f}")
    s_inc = Quantity.from_str(f"{10.0 ** (-size_prec):.{size_prec}f}")
    return CryptoPerpetual(
        instrument_id=iid,
        raw_symbol=Symbol(symbol.upper()),
        base_currency=base_ccy,
        quote_currency=USDT,
        settlement_currency=USDT,
        is_inverse=False,
        price_precision=price_prec,
        size_precision=size_prec,
        price_increment=p_inc,
        size_increment=s_inc,
        ts_event=ts_ns,
        ts_init=ts_ns,
        margin_init=Decimal("0.10"),
        margin_maint=Decimal(str(venue_cfg.maintenance_margin_rate)),
        maker_fee=Decimal(str(venue_cfg.maker_fee_bps / 10_000.0)),
        taker_fee=Decimal(str(venue_cfg.taker_fee_bps / 10_000.0)),
    )


def _format_price(val: float, prec: int, sig_figs: int | None) -> str:
    p = max(10.0 ** (-prec), val)
    if sig_figs is not None:
        p = max(10.0 ** (-prec), round_sig_figs(p, sig_figs))
    return f"{p:.{prec}f}"


def run_nautilus_precision_backtest(
    panel: PerpPanel,
    factor_expression: str,
    venue_cfg: VenueConfig,
    constitution: ConstitutionConfig,
    initial_capital: float = 100_000.0,
    max_symbols: int = 8,
    max_bars: int | None = None,
) -> ParityReport:
    """Run real NautilusTrader BacktestEngine event-driven verification on a PerpPanel slice."""
    # Exclude clearly delisted/unlisted symbols to mirror live universe snapshot
    active_syms = [
        sym for j, sym in enumerate(panel.symbols) if sym != "DEADUSDT" and np.all(panel.is_listed[:, j])
    ][:max_symbols]
    if len(active_syms) < 2:
        active_syms = panel.symbols[: min(max_symbols, len(panel.symbols))]

    sub = panel.subset_symbols(active_syms)
    if max_bars is not None and sub.n_bars > max_bars:
        sub = sub.slice_bars(0, max_bars)

    # Vectorized reference on exact same slice
    pit_mask = build_pit_tradable_mask(sub, constitution)
    scores = compile_and_eval(
        factor_expression,
        sub,
        pit_mask=pit_mask,
        max_ast_depth=constitution.dsl.max_ast_depth,
        max_ast_nodes=constitution.dsl.max_ast_nodes,
    )
    vec_res = run_cross_sectional_backtest(
        scores, sub, venue_cfg, constitution, cost_multiplier=1.0, pit_mask=pit_mask, min_active_symbols=2
    )
    vec_total_return = float(vec_res.equity_curve[-1] - 1.0)

    venue_obj = Venue(venue_cfg.name.upper())
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            logging=LoggingConfig(log_level="ERROR"),
        )
    )
    engine.add_venue(
        venue=venue_obj,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=USDT,
        starting_balances=[Money(initial_capital, USDT)],
        default_leverage=Decimal("5"),
        bar_execution=True,
    )

    first_ts_ns = int(sub.timestamps[0]) * 1_000_000
    bar_spec = make_bar_spec(constitution.bar_step_minutes)

    instruments: list[CryptoPerpetual] = []
    bar_types: list[BarType] = []
    for j, sym in enumerate(sub.symbols):
        col = sub.close[:, j]
        med_p = float(np.nanmedian(col[np.isfinite(col) & (col > 0)]))
        inst = _build_perp_instrument(sym, venue_cfg, med_p, first_ts_ns)
        engine.add_instrument(inst)
        instruments.append(inst)
        bar_types.append(BarType(inst.id, bar_spec, AggregationSource.EXTERNAL))

    # Build chronological event stream (FundingRateUpdate slightly before Bar at same timestamp)
    events = []
    for t in range(sub.n_bars):
        ts_ns = int(sub.timestamps[t]) * 1_000_000
        for j, inst in enumerate(instruments):
            fr = float(sub.funding_rate[t, j])
            if np.isfinite(fr) and fr != 0.0:
                events.append(
                    FundingRateUpdate(
                        instrument_id=inst.id,
                        rate=Decimal(f"{fr:.8f}"),
                        ts_event=ts_ns,
                        ts_init=ts_ns,
                        interval=venue_cfg.funding_interval_hours * 60,
                    )
                )

            o_v = float(sub.open[t, j])
            h_v = float(sub.high[t, j])
            l_v = float(sub.low[t, j])
            c_v = float(sub.close[t, j])
            v_v = max(0.0, float(sub.volume[t, j]))
            if not (np.isfinite(o_v) and np.isfinite(h_v) and np.isfinite(l_v) and np.isfinite(c_v)):
                continue
            h_v = max(h_v, o_v, c_v)
            l_v = min(l_v, o_v, c_v)
            pp = inst.price_precision
            sp = inst.size_precision
            events.append(
                Bar(
                    bar_type=bar_types[j],
                    open=Price.from_str(_format_price(o_v, pp, venue_cfg.price_sig_figs)),
                    high=Price.from_str(_format_price(h_v, pp, venue_cfg.price_sig_figs)),
                    low=Price.from_str(_format_price(l_v, pp, venue_cfg.price_sig_figs)),
                    close=Price.from_str(_format_price(c_v, pp, venue_cfg.price_sig_figs)),
                    volume=Quantity.from_str(f"{max(10.0 ** (-sp), v_v):.{sp}f}"),
                    ts_event=ts_ns,
                    ts_init=ts_ns + 1,  # Ensure FundingRateUpdate arrives just ahead of bar close
                )
            )

    engine.add_data(events)

    strat_cfg = CrossSectionalPerpConfig(
        venue=venue_cfg.name,
        symbols=tuple(sub.symbols),
        bar_step_minutes=constitution.bar_step_minutes,
        factor_expression=factor_expression,
        rebalance_every_bars=constitution.portfolio.rebalance_every_bars,
        target_annual_vol=constitution.portfolio.target_annual_vol,
        max_gross_leverage=constitution.portfolio.max_gross_leverage,
        max_single_weight=constitution.portfolio.max_single_weight,
        long_short_quantile=constitution.portfolio.long_short_quantile,
        lookback_bars=48,
        max_ast_depth=constitution.dsl.max_ast_depth,
        max_ast_nodes=constitution.dsl.max_ast_nodes,
        price_sig_figs=venue_cfg.price_sig_figs,
        initial_capital=initial_capital,
    )
    strategy = CrossSectionalPerpStrategy(strat_cfg)
    engine.add_strategy(strategy)
    engine.run()

    account_df = engine.trader.generate_account_report(venue_obj)
    orders_df = engine.trader.generate_orders_report()
    fills_df = engine.trader.generate_order_fills_report()

    ending_equity = initial_capital
    if not account_df.empty and "total" in account_df.columns:
        ending_equity = float(account_df["total"].iloc[-1])

    pnl = ending_equity - initial_capital
    ret = pnl / initial_capital if initial_capital > 0 else 0.0
    n_orders = int(len(orders_df))
    n_fills = int(len(fills_df))
    dir_agree = bool((ret >= 0 and vec_total_return >= 0) or (ret < 0 and vec_total_return < 0))

    engine.dispose()

    return ParityReport(
        venue=venue_cfg.name,
        factor_expression=factor_expression,
        n_symbols=len(sub.symbols),
        n_bars=sub.n_bars,
        initial_capital=initial_capital,
        ending_equity=ending_equity,
        nautilus_total_pnl=pnl,
        nautilus_total_return=ret,
        nautilus_order_count=n_orders,
        nautilus_fill_count=n_fills,
        funding_updates_received=strategy.funding_updates_received,
        rebalance_count=strategy.rebalance_count,
        vectorized_total_return=vec_total_return,
        direction_agreement=dir_agree,
        status="ok" if n_fills > 0 else "warning",
    )
