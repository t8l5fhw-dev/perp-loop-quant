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

from perp_quant.nautilus.live_config import (
    build_binance_trading_node_config,
    summarize_binance_live_config,
)
from perp_quant.nautilus.strategy import CrossSectionalPerpConfig, CrossSectionalPerpStrategy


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
    summary["config_valid"] = True
    return summary


def build_binance_trading_node(
    strategy_cfg: CrossSectionalPerpConfig,
    testnet: bool = True,
    trader_id: str = "PERP-LOOP-BINANCE-001",
    log_level: str = "INFO",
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
    node.trader.add_strategy(CrossSectionalPerpStrategy(strategy_cfg))
    node.build()
    return node
