"""Offline tests for Binance Vision archive parsing, 404 pre-listing handling, pagination, and PIT alignment."""

from __future__ import annotations

import io
import zipfile

import httpx
import numpy as np
import polars as pl

from perp_quant.data.ingestors.binance import (
    BinanceFuturesIngestor,
    align_pit_universe,
    iter_months,
    parse_funding_csv,
    parse_kline_csv,
)


def _zip_bytes(filename: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, text)
    return buf.getvalue()


def test_iter_months_inclusive() -> None:
    assert iter_months("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]


def test_parse_kline_and_funding_headered_and_headerless() -> None:
    k_header = (
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,tbv,tbqv,ignore\n"
        "1730419200000,70000,71000,69500,70500,100,1730433599999,7050000,10,50,3525000,0\n"
    )
    k_no_header = "1730419200000,70000,71000,69500,70500,100,1730433599999,7050000,10,50,3525000,0\n"
    assert parse_kline_csv(k_header) == parse_kline_csv(k_no_header)

    f_header = "calc_time,funding_interval_hours,last_funding_rate\n1730419200001,8,0.00012\n"
    f_no_header = "1730419200001,8,0.00012\n"
    step_ms = 4 * 3600 * 1000
    assert parse_funding_csv(f_header, step_ms) == parse_funding_csv(f_no_header, step_ms)
    assert parse_funding_csv(f_header, step_ms)[1730419200000] == 0.00012


def test_vision_404_prelisting_and_pit_alignment(tmp_path) -> None:
    t0 = 1730419200000
    t1 = t0 + 4 * 3600 * 1000
    btc_k = _zip_bytes(
        "BTCUSDT-4h-2024-11.csv",
        "open_time,open,high,low,close,volume,close_time,quote_volume,count,tbv,tbqv,ignore\n"
        f"{t0},70000,70500,69500,70200,10,0,702000,1,5,351000,0\n"
        f"{t1},70200,70800,70000,70600,12,0,847200,1,6,423600,0\n",
    )
    btc_f = _zip_bytes(
        "BTCUSDT-fundingRate-2024-11.csv",
        f"calc_time,funding_interval_hours,last_funding_rate\n{t0 + 1},8,0.00015\n",
    )
    # NEWUSDT only listed at t1 (and 404 for 2024-10)
    new_k = _zip_bytes(
        "NEWUSDT-4h-2024-11.csv",
        f"{t1},10,11,9.5,10.5,100,0,1050,1,50,525,0\n",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "BTCUSDT-4h-2024-11.zip" in path:
            return httpx.Response(200, content=btc_k)
        if "BTCUSDT-fundingRate-2024-11.zip" in path:
            return httpx.Response(200, content=btc_f)
        if "NEWUSDT-4h-2024-11.zip" in path:
            return httpx.Response(200, content=new_k)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        ing = BinanceFuturesIngestor(client=client)
        df = ing.fetch_history_range(
            symbols=["BTCUSDT", "NEWUSDT"],
            interval="4h",
            start_month="2024-10",
            end_month="2024-11",
            include_rest_tail=False,
            cache_dir=tmp_path / "cache",
        )

    assert df.height == 4  # 2 timestamps * 2 symbols
    row_pre = df.filter((pl.col("symbol") == "NEWUSDT") & (pl.col("ts") == t0))
    assert row_pre.get_column("is_listed").item() is False
    assert np.isnan(row_pre.get_column("close").item())
    assert row_pre.get_column("quote_volume").item() == 0.0

    row_btc_t0 = df.filter((pl.col("symbol") == "BTCUSDT") & (pl.col("ts") == t0))
    assert row_btc_t0.get_column("is_listed").item() is True
    assert row_btc_t0.get_column("funding_rate").item() == 0.00015

    # Verify cache files written
    assert (tmp_path / "cache" / "klines/BTCUSDT/4h/BTCUSDT-4h-2024-11.zip").exists()


def test_rest_pagination_loops_forward() -> None:
    step = 4 * 3600 * 1000
    t0 = 1730419200000
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        start = int(request.url.params["startTime"])
        if start == t0:
            return httpx.Response(
                200,
                json=[
                    [t0, "100", "101", "99", "100.5", "10", t0 + step - 1, "1005"],
                    [t0 + step, "100.5", "102", "100", "101", "11", t0 + 2 * step - 1, "1111"],
                ],
            )
        return httpx.Response(
            200,
            json=[
                [t0 + 2 * step, "101", "103", "100.5", "102", "12", t0 + 3 * step - 1, "1224"],
            ],
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ing = BinanceFuturesIngestor(client=client)
        res = ing.fetch_klines_paginated("BTCUSDT", "4h", t0, t0 + 3 * step, limit=2)

    assert calls == 2
    assert sorted(res.keys()) == [t0, t0 + step, t0 + 2 * step]
    assert align_pit_universe([] if False else [ing._build_symbol_frame("BTCUSDT", res, {}, {})]).height == 3
