"""Unified Typer CLI for perp-loop-quant."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from perp_quant.config import load_constitution, load_venue
from perp_quant.data.ingestors.binance import BinanceFuturesIngestor
from perp_quant.data.ingestors.hyperliquid import HyperliquidIngestor
from perp_quant.data.splits import HoldoutAlreadySpentError, StageStore
from perp_quant.data.synthetic import generate_synthetic_perp_dataset
from perp_quant.loop.proposer import HeuristicEvolutionProposer, OpenAICompatibleProposer
from perp_quant.loop.runner import BoundedResearchLoop, run_one_use_holdout
from perp_quant.nautilus.precision_backtest import run_nautilus_precision_backtest
from perp_quant.watchdog.kill_switch import (
    BinanceFuturesWatchdogClient,
    HyperliquidWatchdogClient,
    KillSwitchDaemon,
    MockWatchdogVenueClient,
)

app = typer.Typer(
    name="perp-quant",
    help="Dual-loop bounded evolutionary framework for crypto perpetual futures (Binance & Hyperliquid).",
    no_args_is_help=True,
)
console = Console()


@app.command("init-synthetic")
def init_synthetic(
    out: Path = typer.Option(..., "--out", help="Output directory for synthetic staged parquet store"),
    venue: str = typer.Option("BINANCE", "--venue", help="BINANCE or HYPERLIQUID"),
    n_symbols: int = typer.Option(12, "--symbols"),
    n_bars: int = typer.Option(1800, "--bars"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Generate a synthetic multi-regime perpetual futures dataset with planted alpha."""
    const = load_constitution()
    store = generate_synthetic_perp_dataset(
        output_dir=out,
        venue=venue,
        n_symbols=n_symbols,
        n_bars=n_bars,
        bar_hours=int(const.bar_hours),
        seed=seed,
    )
    manifest = store.load_manifest()
    table = Table(title=f"Synthetic Dataset Initialized ({manifest.venue})")
    table.add_column("Split")
    table.add_column("Rows", justify="right")
    table.add_column("Bars", justify="right")
    table.add_column("SHA-256 (prefix)")
    for name, meta in manifest.splits.items():
        table.add_row(name, str(meta.row_count), str(meta.n_bars), meta.sha256[:16])
    console.print(table)
    console.print(f"[green]Manifest hash:[/green] {manifest.manifest_hash}")


@app.command("ingest")
def ingest(
    venue: str = typer.Option("BINANCE", "--venue", help="BINANCE or HYPERLIQUID"),
    symbols: str = typer.Option("BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT", "--symbols", help="Comma-separated symbols"),
    interval: str = typer.Option("4h", "--interval"),
    limit: int = typer.Option(500, "--limit"),
    out: Path = typer.Option(..., "--out", help="Output directory for staged parquet store"),
) -> None:
    """Fetch public historical perpetual futures data (no API key required)."""
    sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    v = venue.upper()
    if v in {"BINANCE", "BINANCE_FUTURES"}:
        df = BinanceFuturesIngestor().fetch_universe(sym_list, interval=interval, limit=limit)
        venue_name = "BINANCE"
    elif v in {"HYPERLIQUID", "HL"}:
        df = HyperliquidIngestor().fetch_universe(sym_list, interval=interval, lookback_bars=limit)
        venue_name = "HYPERLIQUID"
    else:
        raise typer.BadParameter(f"Unsupported venue: {venue}")
    store = StageStore.materialize(df, output_dir=out, venue=venue_name, bar_interval=interval)
    console.print(f"[green]Ingested {df.height} rows into {store.root_dir}[/green]")


@app.command("run-loop")
def run_loop(
    data_dir: Path = typer.Option(..., "--data-dir"),
    campaign_dir: Path = typer.Option(..., "--campaign-dir"),
    venue: str = typer.Option("BINANCE", "--venue"),
    proposer: str = typer.Option("heuristic", "--proposer", help="heuristic or llm"),
    campaign_id: str | None = typer.Option(None, "--campaign-id"),
) -> None:
    """Run bounded Discovery -> Shortlist -> Validation R&D loop (stops at holdout_ready)."""
    const = load_constitution()
    venue_cfg = load_venue(venue)
    store = StageStore(data_dir)
    if proposer.lower() == "heuristic":
        prop = HeuristicEvolutionProposer()
    elif proposer.lower() == "llm":
        prop = OpenAICompatibleProposer()
    else:
        raise typer.BadParameter("proposer must be 'heuristic' or 'llm'")

    loop = BoundedResearchLoop(
        stage_store=store,
        campaign_dir=campaign_dir,
        constitution=const,
        venue_cfg=venue_cfg,
        proposer=prop,
        campaign_id=campaign_id,
    )
    summary = loop.run()

    table = Table(title=f"Campaign Summary: {summary.campaign_id} ({summary.status})")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Contract Hash", summary.contract_hash[:20] + "...")
    table.add_row("Scientific Trials", str(summary.scientific_trials))
    table.add_row("Refusals (non-trial)", str(summary.refusals))
    table.add_row("Discovery Passers", str(summary.discovery_passers))
    table.add_row("Shortlist Size", str(len(summary.shortlist)))
    table.add_row("Validation Survivors", str(len(summary.validation_survivors)))
    table.add_row("CSCV PBO", f"{summary.cscv_pbo:.3f}" if summary.cscv_pbo is not None else "n/a")
    table.add_row("Ledger Head", summary.ledger_last_hash[:20] + "...")
    if summary.breaker_reason:
        table.add_row("Breaker", summary.breaker_reason)
    console.print(table)

    if summary.validation_survivors:
        s_table = Table(title="Validation Survivors (holdout_ready)")
        s_table.add_column("Name")
        s_table.add_column("Disc Sharpe", justify="right")
        s_table.add_column("Val Sharpe", justify="right")
        s_table.add_column("Val BTC Beta", justify="right")
        s_table.add_column("Expression")
        for c in summary.validation_survivors:
            dsr = c.discovery_verdict.metrics["base_net_sharpe"]
            vsr = c.validation_verdict.metrics["base_net_sharpe"] if c.validation_verdict else 0.0
            vbt = c.validation_verdict.metrics["btc_beta"] if c.validation_verdict else 0.0
            s_table.add_row(c.name, f"{dsr:.2f}", f"{vsr:.2f}", f"{vbt:.3f}", c.expression)
        console.print(s_table)


@app.command("unlock-holdout")
def unlock_holdout(
    data_dir: Path = typer.Option(..., "--data-dir"),
    campaign_dir: Path = typer.Option(..., "--campaign-dir"),
    venue: str = typer.Option("BINANCE", "--venue"),
) -> None:
    """Irreversibly unlock the one-use holdout stage and export research-only finding JSON."""
    const = load_constitution()
    venue_cfg = load_venue(venue)
    store = StageStore(data_dir)
    try:
        finding = run_one_use_holdout(campaign_dir, store, const, venue_cfg)
    except HoldoutAlreadySpentError as exc:
        console.print(f"[red]BLOCKED:[/red] {exc}")
        raise typer.Exit(code=1)

    console.print(f"[bold]Holdout Status:[/bold] {finding.status}")
    console.print(f"[bold]Authority:[/bold] {finding.authority} (execution_authorized={finding.execution_authorized})")
    if finding.winner:
        console.print(f"[green]Winner:[/green] {finding.winner.name} -> {finding.winner.expression}")
    console.print(f"Finding saved to: {campaign_dir / 'holdout_finding.json'}")


@app.command("nautilus-verify")
def nautilus_verify(
    data_dir: Path = typer.Option(..., "--data-dir"),
    split: str = typer.Option("validation", "--split"),
    expr: str = typer.Option("-cs_zscore(ts_mean(funding_rate, 6))", "--expr"),
    venue: str = typer.Option("BINANCE", "--venue"),
    max_symbols: int = typer.Option(8, "--max-symbols"),
    max_bars: int = typer.Option(120, "--max-bars"),
) -> None:
    """Run event-driven NautilusTrader BacktestEngine precision verification."""
    const = load_constitution()
    venue_cfg = load_venue(venue)
    store = StageStore(data_dir)
    if split not in ("discovery", "validation"):
        raise typer.BadParameter("Use 'discovery' or 'validation' for parity checks.")
    panel = store.load_stage(split)  # type: ignore[arg-type]
    report = run_nautilus_precision_backtest(
        panel=panel,
        factor_expression=expr,
        venue_cfg=venue_cfg,
        constitution=const,
        max_symbols=max_symbols,
        max_bars=max_bars,
    )
    table = Table(title=f"NautilusTrader Parity Report ({report.venue})")
    table.add_column("Field")
    table.add_column("Value")
    for k, v in report.model_dump().items():
        table.add_row(k, str(v))
    console.print(table)


@app.command("run-watchdog")
def run_watchdog(
    venue: str = typer.Option("MOCK", "--venue", help="MOCK, BINANCE, or HYPERLIQUID"),
    dry_run: bool = typer.Option(True, "--dry-run/--live"),
    once: bool = typer.Option(False, "--once"),
    state_path: Path = typer.Option(Path("./watchdog_state.json"), "--state-path"),
    testnet: bool = typer.Option(True, "--testnet/--mainnet"),
) -> None:
    """Run the standalone Kill Switch risk watchdog independent of the trading engine."""
    const = load_constitution()
    v = venue.upper()
    if v == "MOCK":
        client = MockWatchdogVenueClient()
    elif v in {"BINANCE", "BINANCE_FUTURES"}:
        client = BinanceFuturesWatchdogClient(testnet=testnet)
    elif v in {"HYPERLIQUID", "HL"}:
        client = HyperliquidWatchdogClient(testnet=testnet)
    else:
        raise typer.BadParameter(f"Unsupported venue: {venue}")

    daemon = KillSwitchDaemon(
        venue_client=client,
        config=const.watchdog,
        state_path=state_path,
        dry_run=dry_run,
    )
    if once:
        actions = daemon.evaluate_once()
        for a in actions:
            console.print(f"[{a.severity.upper()}] {a.trigger}: {a.detail} -> {a.action_taken}")
    else:
        console.print(f"Starting watchdog for {v} (dry_run={dry_run}, poll={const.watchdog.poll_interval_sec}s)")
        daemon.run_forever()


if __name__ == "__main__":
    app()
