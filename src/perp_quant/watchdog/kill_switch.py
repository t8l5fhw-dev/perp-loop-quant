"""Standalone Kill Switch watchdog daemon independent of the NautilusTrader execution process."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlencode

import httpx
from pydantic import BaseModel, Field

from perp_quant.config import WatchdogConfig


class AccountSnapshot(BaseModel):
    equity: float
    day_start_equity: float
    peak_equity: float
    margin_ratio: float  # available/total equity buffer ratio (higher is safer)
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class PositionSnapshot(BaseModel):
    symbol: str
    qty: float  # positive=long, negative=short
    notional_usd: float


class KillSwitchAction(BaseModel):
    severity: Literal["info", "warning", "critical"]
    trigger: str
    detail: str
    action_taken: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class WatchdogVenueClient(Protocol):
    def fetch_account(self) -> AccountSnapshot: ...
    def fetch_positions(self) -> list[PositionSnapshot]: ...
    def fetch_funding_rates(self) -> dict[str, float]: ...
    def cancel_all_orders(self) -> bool: ...
    def close_position_reduce_only(self, symbol: str, qty: float) -> bool: ...


class MockWatchdogVenueClient:
    """In-memory controllable venue client for tests and dry-run verification."""

    def __init__(
        self,
        account: AccountSnapshot | None = None,
        positions: list[PositionSnapshot] | None = None,
        funding_rates: dict[str, float] | None = None,
    ):
        self.account = account or AccountSnapshot(
            equity=100_000.0,
            day_start_equity=100_000.0,
            peak_equity=100_000.0,
            margin_ratio=0.80,
        )
        self.positions: list[PositionSnapshot] = list(positions or [])
        self.funding_rates: dict[str, float] = dict(funding_rates or {"BTCUSDT": 0.0001})
        self.canceled_all: bool = False
        self.closed_positions: list[tuple[str, float]] = []

    def fetch_account(self) -> AccountSnapshot:
        return self.account

    def fetch_positions(self) -> list[PositionSnapshot]:
        return list(self.positions)

    def fetch_funding_rates(self) -> dict[str, float]:
        return dict(self.funding_rates)

    def cancel_all_orders(self) -> bool:
        self.canceled_all = True
        return True

    def close_position_reduce_only(self, symbol: str, qty: float) -> bool:
        self.closed_positions.append((symbol, qty))
        self.positions = [p for p in self.positions if p.symbol != symbol]
        return True


class BinanceFuturesWatchdogClient:
    """Minimal direct REST client for Binance USD-M Futures independent of NautilusTrader."""

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        testnet: bool = True,
        timeout: float = 10.0,
    ):
        self.api_key = api_key or os.environ.get("BINANCE_FUTURES_API_KEY", "")
        self.api_secret = api_secret or os.environ.get("BINANCE_FUTURES_API_SECRET", "")
        self.base_url = "https://testnet.binancefuture.com" if testnet else "https://fapi.binance.com"
        self.timeout = timeout
        self._peak_equity = 0.0
        self._day_start_equity = 0.0

    def _signed_request(self, method: str, path: str, params: dict[str, Any] | None = None) -> Any:
        if not self.api_key or not self.api_secret:
            raise RuntimeError("BINANCE_FUTURES_API_KEY / BINANCE_FUTURES_API_SECRET must be set.")
        p = dict(params or {})
        p["timestamp"] = int(time.time() * 1000)
        p["recvWindow"] = 5000
        query = urlencode(p)
        sig = hmac.new(self.api_secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
        url = f"{self.base_url}{path}?{query}&signature={sig}"
        headers = {"X-MBX-APIKEY": self.api_key}
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.request(method, url, headers=headers)
            resp.raise_for_status()
            return resp.json()

    def fetch_account(self) -> AccountSnapshot:
        data = self._signed_request("GET", "/fapi/v2/account")
        equity = float(data.get("totalMarginBalance", 0.0))
        maint = float(data.get("totalMaintMargin", 0.0))
        margin_ratio = 1.0 if equity <= 0 and maint <= 0 else max(0.0, 1.0 - (maint / max(equity, 1e-9)))
        if self._day_start_equity <= 0:
            self._day_start_equity = equity
        self._peak_equity = max(self._peak_equity, equity)
        return AccountSnapshot(
            equity=equity,
            day_start_equity=self._day_start_equity,
            peak_equity=self._peak_equity,
            margin_ratio=margin_ratio,
        )

    def fetch_positions(self) -> list[PositionSnapshot]:
        data = self._signed_request("GET", "/fapi/v2/positionRisk")
        out: list[PositionSnapshot] = []
        for row in data:
            qty = float(row.get("positionAmt", 0.0))
            if abs(qty) > 0:
                mark = float(row.get("markPrice", 0.0))
                out.append(PositionSnapshot(symbol=row["symbol"], qty=qty, notional_usd=abs(qty * mark)))
        return out

    def fetch_funding_rates(self) -> dict[str, float]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(f"{self.base_url}/fapi/v1/premiumIndex")
            resp.raise_for_status()
            rows = resp.json()
        return {r["symbol"]: float(r.get("lastFundingRate", 0.0)) for r in rows}

    def cancel_all_orders(self) -> bool:
        for pos in self.fetch_positions():
            self._signed_request("DELETE", "/fapi/v1/allOpenOrders", {"symbol": pos.symbol})
        return True

    def close_position_reduce_only(self, symbol: str, qty: float) -> bool:
        side = "SELL" if qty > 0 else "BUY"
        self._signed_request(
            "POST",
            "/fapi/v1/order",
            {
                "symbol": symbol,
                "side": side,
                "type": "MARKET",
                "quantity": abs(qty),
                "reduceOnly": "true",
            },
        )
        return True


class KillSwitchDaemon:
    """Iron-clad deterministic risk monitor that cancels & flattens positions on hard breaches."""

    def __init__(
        self,
        venue_client: WatchdogVenueClient,
        config: WatchdogConfig,
        state_path: Path | str | None = None,
        expected_positions_path: Path | str | None = None,
        webhook_url: str | None = None,
        telegram_bot_token: str | None = None,
        telegram_chat_id: str | None = None,
        dry_run: bool = False,
    ):
        self.client = venue_client
        self.cfg = config
        self.state_path = Path(state_path) if state_path else None
        self.expected_positions_path = Path(expected_positions_path) if expected_positions_path else None
        self.webhook_url = webhook_url or os.environ.get("WATCHDOG_WEBHOOK_URL")
        self.telegram_bot_token = telegram_bot_token or os.environ.get("TELEGRAM_BOT_TOKEN")
        self.telegram_chat_id = telegram_chat_id or os.environ.get("TELEGRAM_CHAT_ID")
        self.dry_run = dry_run
        self.history: list[KillSwitchAction] = []

    def _load_expected_positions(self) -> dict[str, float] | None:
        if self.expected_positions_path is None or not self.expected_positions_path.exists():
            return None
        try:
            data = json.loads(self.expected_positions_path.read_text(encoding="utf-8"))
            pos = data.get("positions", data) if isinstance(data, dict) else None
            if isinstance(pos, dict):
                return {str(k): float(v) for k, v in pos.items()}
        except Exception:
            return None
        return None

    def _notify(self, action: KillSwitchAction) -> None:
        if self.webhook_url:
            try:
                with httpx.Client(timeout=5.0) as client:
                    client.post(self.webhook_url, json=action.model_dump())
            except Exception:
                pass
        if self.telegram_bot_token and self.telegram_chat_id:
            msg = (
                f"[{action.severity.upper()}] perp-loop-quant KillSwitch\n"
                f"Trigger: {action.trigger}\n"
                f"Detail: {action.detail}\n"
                f"Action: {action.action_taken}"
            )
            try:
                url = f"https://api.telegram.org/bot{self.telegram_bot_token}/sendMessage"
                with httpx.Client(timeout=5.0) as client:
                    client.post(url, json={"chat_id": self.telegram_chat_id, "text": msg})
            except Exception:
                pass

    def _persist_state(
        self,
        account: AccountSnapshot,
        positions: list[PositionSnapshot],
        actions: list[KillSwitchAction],
    ) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "account": account.model_dump(),
            "positions": [p.model_dump() for p in positions],
            "actions": [a.model_dump() for a in actions],
            "dry_run": self.dry_run,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _flatten_all(self, positions: list[PositionSnapshot], trigger: str, detail: str) -> KillSwitchAction:
        if self.dry_run:
            act_str = f"DRY_RUN: would cancel all orders and reduce-only close {len(positions)} positions"
        else:
            self.client.cancel_all_orders()
            closed: list[str] = []
            for p in positions:
                if abs(p.qty) > 0:
                    self.client.close_position_reduce_only(p.symbol, p.qty)
                    closed.append(p.symbol)
            act_str = f"CANCELED_ALL_ORDERS & REDUCE_ONLY_CLOSED: {closed}"

        action = KillSwitchAction(
            severity="critical",
            trigger=trigger,
            detail=detail,
            action_taken=act_str,
        )
        self._notify(action)
        return action

    def evaluate_once(
        self,
        expected_positions: dict[str, float] | None = None,
    ) -> list[KillSwitchAction]:
        account = self.client.fetch_account()
        positions = self.client.fetch_positions()
        funding_rates = self.client.fetch_funding_rates()
        expected = expected_positions if expected_positions is not None else self._load_expected_positions()

        actions: list[KillSwitchAction] = []
        breaches: list[tuple[str, str]] = []

        # 1. Maintenance margin ratio check
        if account.margin_ratio < self.cfg.min_margin_ratio:
            breaches.append(
                (
                    "low_margin_ratio",
                    f"margin_ratio={account.margin_ratio:.4f} < min={self.cfg.min_margin_ratio:.4f}",
                )
            )

        # 2. Daily drawdown check
        if account.day_start_equity > 0:
            daily_dd = max(0.0, 1.0 - account.equity / account.day_start_equity)
            if daily_dd > self.cfg.max_daily_drawdown:
                breaches.append(
                    (
                        "daily_drawdown",
                        f"daily_drawdown={daily_dd:.4f} > max={self.cfg.max_daily_drawdown:.4f}",
                    )
                )

        # 3. Total peak-to-trough drawdown check
        if account.peak_equity > 0:
            total_dd = max(0.0, 1.0 - account.equity / account.peak_equity)
            if total_dd > self.cfg.max_total_drawdown:
                breaches.append(
                    (
                        "total_drawdown",
                        f"total_drawdown={total_dd:.4f} > max={self.cfg.max_total_drawdown:.4f}",
                    )
                )

        # 4. Position reconciliation drift check
        if expected is not None:
            actual_map = {p.symbol: p.qty for p in positions}
            all_syms = set(actual_map) | set(expected)
            for sym in sorted(all_syms):
                exp_q = float(expected.get(sym, 0.0))
                act_q = float(actual_map.get(sym, 0.0))
                denom = max(abs(exp_q), abs(act_q), 1e-9)
                drift = abs(act_q - exp_q) / denom
                if drift > self.cfg.max_position_drift_pct:
                    breaches.append(
                        (
                            "position_drift",
                            f"{sym}: expected={exp_q:.6f}, actual={act_q:.6f}, drift={drift:.3f} > {self.cfg.max_position_drift_pct:.3f}",
                        )
                    )

        # 5. Extreme funding rate spike check
        for sym, rate in funding_rates.items():
            if abs(rate) > self.cfg.max_abs_funding_rate_8h:
                breaches.append(
                    (
                        "extreme_funding_spike",
                        f"{sym}: funding_rate={rate:.6f} exceeds +/-{self.cfg.max_abs_funding_rate_8h:.6f}",
                    )
                )

        if breaches:
            primary_trigger = breaches[0][0]
            detail = "; ".join(f"{t}: {d}" for t, d in breaches)
            actions.append(self._flatten_all(positions, primary_trigger, detail))
        else:
            actions.append(
                KillSwitchAction(
                    severity="info",
                    trigger="healthy",
                    detail=f"equity={account.equity:.2f}, margin_ratio={account.margin_ratio:.3f}, open_positions={len(positions)}",
                    action_taken="none",
                )
            )

        self.history.extend(actions)
        self._persist_state(account, positions, actions)
        return actions

    def run_forever(self, interval_sec: int | None = None, max_ticks: int | None = None) -> None:
        sleep_s = interval_sec if interval_sec is not None else self.cfg.poll_interval_sec
        ticks = 0
        while max_ticks is None or ticks < max_ticks:
            self.evaluate_once()
            ticks += 1
            if max_ticks is None or ticks < max_ticks:
                time.sleep(sleep_s)
