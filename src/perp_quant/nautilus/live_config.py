"""Real NautilusTrader TradingNodeConfig builder for Binance USD-M Futures.

Credentials are read strictly from environment variables (never hardcoded).
Default environment is testnet=True with execution reconciliation enabled.
"""

from __future__ import annotations

import os
from typing import Any

from nautilus_trader.adapters.binance import (
    BINANCE,
    BinanceDataClientConfig,
    BinanceExecClientConfig,
    BinanceInstrumentProviderConfig,
)
from nautilus_trader.adapters.binance.common.enums import BinanceAccountType, BinanceEnvironment
from nautilus_trader.config import LoggingConfig
from nautilus_trader.live.config import LiveExecEngineConfig, TradingNodeConfig

from perp_quant.nautilus.strategy import CrossSectionalPerpConfig, make_instrument_id


def build_binance_trading_node_config(
    strategy_cfg: CrossSectionalPerpConfig,
    testnet: bool = True,
    trader_id: str = "PERP-LOOP-BINANCE-001",
    log_level: str = "INFO",
    reconciliation_lookback_mins: int = 1440,
) -> TradingNodeConfig:
    """Build a validated NautilusTrader TradingNodeConfig for Binance USD-M Perpetual Futures."""
    api_key = os.environ.get("BINANCE_FUTURES_API_KEY") or None
    api_secret = os.environ.get("BINANCE_FUTURES_API_SECRET") or None
    env = BinanceEnvironment.TESTNET if testnet else BinanceEnvironment.LIVE

    load_ids = frozenset(make_instrument_id(sym, "BINANCE") for sym in strategy_cfg.symbols)
    provider_cfg = BinanceInstrumentProviderConfig(load_ids=load_ids)

    data_cfg = BinanceDataClientConfig(
        api_key=api_key,
        api_secret=api_secret,
        account_type=BinanceAccountType.USDT_FUTURES,
        environment=env,
        instrument_provider=provider_cfg,
        use_agg_trade_ticks=False,
    )
    exec_cfg = BinanceExecClientConfig(
        api_key=api_key,
        api_secret=api_secret,
        account_type=BinanceAccountType.USDT_FUTURES,
        environment=env,
        instrument_provider=provider_cfg,
        use_reduce_only=True,
        use_position_ids=True,
        recv_window_ms=5000,
    )

    return TradingNodeConfig(
        trader_id=trader_id,
        logging=LoggingConfig(log_level=log_level),
        exec_engine=LiveExecEngineConfig(
            reconciliation=True,
            reconciliation_lookback_mins=reconciliation_lookback_mins,
        ),
        data_clients={BINANCE: data_cfg},
        exec_clients={BINANCE: exec_cfg},
    )


def summarize_binance_live_config(
    strategy_cfg: CrossSectionalPerpConfig,
    testnet: bool = True,
) -> dict[str, Any]:
    """Return a non-secret summary dictionary describing the Binance live configuration."""
    return {
        "venue": "BINANCE",
        "account_type": "USDT_FUTURES",
        "environment": "testnet" if testnet else "live",
        "reconciliation": True,
        "api_key_configured": bool(os.environ.get("BINANCE_FUTURES_API_KEY")),
        "api_secret_configured": bool(os.environ.get("BINANCE_FUTURES_API_SECRET")),
        "symbols": list(strategy_cfg.symbols),
        "factor_expression": strategy_cfg.factor_expression,
        "execution_mode": strategy_cfg.execution_mode,
        "expected_positions_path": strategy_cfg.expected_positions_path,
    }
