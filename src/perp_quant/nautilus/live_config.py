"""Live TradingNode configuration builders for Binance USD-M Futures & Hyperliquid.

Credentials are read strictly from environment variables (never hardcoded).
Default environment is testnet=True with execution reconciliation enabled.
"""

from __future__ import annotations

import os
from typing import Any

from perp_quant.nautilus.strategy import CrossSectionalPerpConfig


def build_binance_live_config(
    strategy_cfg: CrossSectionalPerpConfig,
    testnet: bool = True,
) -> dict[str, Any]:
    """Return a clean live TradingNode config dict for Binance USD-M Futures."""
    return {
        "venue": "BINANCE",
        "environment": "testnet" if testnet else "mainnet",
        "reconciliation": True,
        "reconciliation_lookback_mins": 1440,
        "data_client": {
            "account_type": "USDT_FUTURES",
            "api_key_env": "BINANCE_FUTURES_API_KEY",
            "api_secret_env": "BINANCE_FUTURES_API_SECRET",
            "api_key_configured": bool(os.environ.get("BINANCE_FUTURES_API_KEY")),
            "api_secret_configured": bool(os.environ.get("BINANCE_FUTURES_API_SECRET")),
            "environment": "testnet" if testnet else "live",
            "use_agg_trade_ticks": False,
        },
        "exec_client": {
            "account_type": "USDT_FUTURES",
            "api_key_env": "BINANCE_FUTURES_API_KEY",
            "api_secret_env": "BINANCE_FUTURES_API_SECRET",
            "use_reduce_only": True,
            "use_position_ids": True,
            "recv_window_ms": 5000,
        },
        "strategy": strategy_cfg.dict() if hasattr(strategy_cfg, "dict") else {
            "venue": strategy_cfg.venue,
            "symbols": list(strategy_cfg.symbols),
            "factor_expression": strategy_cfg.factor_expression,
            "bar_step_minutes": strategy_cfg.bar_step_minutes,
        },
    }


def build_hyperliquid_live_config(
    strategy_cfg: CrossSectionalPerpConfig,
    testnet: bool = True,
) -> dict[str, Any]:
    """Return a clean live TradingNode config dict for Hyperliquid Perpetuals."""
    return {
        "venue": "HYPERLIQUID",
        "environment": "testnet" if testnet else "mainnet",
        "reconciliation": True,
        "reconciliation_lookback_mins": 1440,
        "data_client": {
            "product_types": ["PERP"],
            "environment": "testnet" if testnet else "mainnet",
        },
        "exec_client": {
            "product_types": ["PERP"],
            "private_key_env": "HYPERLIQUID_PRIVATE_KEY",
            "account_address_env": "HYPERLIQUID_ACCOUNT_ADDRESS",
            "vault_address_env": "HYPERLIQUID_VAULT_ADDRESS",
            "private_key_configured": bool(os.environ.get("HYPERLIQUID_PRIVATE_KEY")),
            "normalize_prices": True,  # Enforces Hyperliquid 5-significant-figure tick compliance
        },
        "strategy": strategy_cfg.dict() if hasattr(strategy_cfg, "dict") else {
            "venue": strategy_cfg.venue,
            "symbols": list(strategy_cfg.symbols),
            "factor_expression": strategy_cfg.factor_expression,
            "bar_step_minutes": strategy_cfg.bar_step_minutes,
        },
    }
