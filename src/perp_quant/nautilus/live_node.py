"""NautilusTrader live TradingNode factory and dry-run validator for Binance USD-M Futures."""

from __future__ import annotations

import os
from typing import Any

from nautilus_trader.adapters.binance import (
    BINANCE,
    BinanceLiveDataClientFactory,
    BinanceLiveExecClientFactory,
)
from nautilus_trader.live.node import TradingNode

from perp_quant.data.ingestors.binance import BinanceFuturesIngestor
from perp_quant.data.schema import PerpPanel
from perp_quant.nautilus.live_config import (
    build_binance_trading_node_config,
    summarize_binance_live_config,
)
from perp_quant.nautilus.strategy import CrossSectionalPerpConfig, CrossSectionalPerpStrategy


def _bar_interval_from_minutes(minutes: int) -> str:
    mapping = {15: "15m", 60: "1h", 240: "4h", 1440: "1d"}
    if minutes not in mapping:
        raise ValueError(f"Unsupported bar_step_minutes for REST warmup: {minutes}")
    return mapping[minutes]


def warmup_strategy_from_binance(
    strategy: CrossSectionalPerpStrategy,
    interval: str | None = None,
    bars: int | None = None,
) -> int:
    """Warm up strategy rolling buffers from Binance public REST (zero API key required)."""
    iv = interval or _bar_interval_from_minutes(strategy.cfg.bar_step_minutes)
    limit = bars if bars is not None else strategy.cfg.lookback_bars
    df = BinanceFuturesIngestor().fetch_universe(
        symbols=list(strategy.cfg.symbols),
        interval=iv,
        limit=min(max(limit, 16), 500),
    )
    panel = PerpPanel.from_polars(df)
    return strategy.warmup_from_panel(panel)


def validate_live_setup(
    strategy_cfg: CrossSectionalPerpConfig,
    testnet: bool = True,
) -> dict[str, Any]:
    """Validate TradingNodeConfig construction without opening live network connections."""
    node_cfg = build_binance_trading_node_config(strategy_cfg, testnet=testnet)
    summary = summarize_binance_live_config(strategy_cfg, testnet=testnet)
    summary["trader_id"] = str(node_cfg.trader_id)
    summary["data_clients"] = list(node_cfg.data_clients.keys())
    summary["exec_clients"] = list(node_cfg.exec_clients.keys())
    summary["lookback_bars"] = strategy_cfg.lookback_bars
    summary["config_valid"] = True
    return summary


def build_binance_trading_node(
    strategy_cfg: CrossSectionalPerpConfig,
    testnet: bool = True,
    trader_id: str = "PERP-LOOP-BINANCE-001",
    log_level: str = "INFO",
    warmup: bool = True,
) -> TradingNode:
    """Build a ready-to-run TradingNode wired with Binance USD-M live factories & CrossSectionalPerpStrategy."""
    if not os.environ.get("BINANCE_FUTURES_API_KEY") or not os.environ.get("BINANCE_FUTURES_API_SECRET"):
        raise RuntimeError(
            "BINANCE_FUTURES_API_KEY and BINANCE_FUTURES_API_SECRET must be set in environment."
        )
    node_cfg = build_binance_trading_node_config(
        strategy_cfg,
        testnet=testnet,
        trader_id=trader_id,
        log_level=log_level,
    )
    node = TradingNode(config=node_cfg)
    node.add_data_client_factory(BINANCE, BinanceLiveDataClientFactory)
    node.add_exec_client_factory(BINANCE, BinanceLiveExecClientFactory)
    strategy = CrossSectionalPerpStrategy(strategy_cfg)
    if warmup:
        warmup_strategy_from_binance(strategy)
    node.trader.add_strategy(strategy)
    node.build()
    return node
