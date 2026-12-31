"""Unified Typer CLI for perp-loop-quant (Binance USD-M Perpetual Futures)."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from perp_quant.config import load_constitution, load_venue
from perp_quant.data.ingestors.binance import (
    DEFAULT_BINANCE_UNIVERSE,
    EXTENDED_BINANCE_UNIVERSE,
    BinanceFuturesIngestor,
)
from perp_quant.data.ingestors.tradfi import (
    DEFAULT_TRADFI_SYMBOL_MAP,
    YahooTradFiIngestor,
)
from perp_quant.data.splits import HoldoutAlreadySpentError, StageStore
from perp_quant.data.synthetic import generate_synthetic_perp_dataset
from perp_quant.loop.proposer import (
    HeuristicEvolutionProposer,
    LLMSemanticAuditor,
    MockSemanticAuditor,
    OpenAICompatibleProposer,
)
from perp_quant.loop.runner import BoundedResearchLoop, run_one_use_holdout
from perp_quant.loop.session import AgentCampaignSession
from perp_quant.nautilus.live_node import build_binance_trading_node, validate_live_setup
from perp_quant.nautilus.precision_backtest import run_nautilus_precision_backtest
from perp_quant.nautilus.strategy import CrossSectionalPerpConfig
from perp_quant.shadow.runner import MainnetShadowRunner
from perp_quant.watchdog.kill_switch import (
    BinanceFuturesWatchdogClient,
    KillSwitchDaemon,
    MockWatchdogVenueClient,
)

app = typer.Typer(
    name="perp-quant",
    help="Dual-loop bounded evolutionary quant framework for Binance USD-M Perpetual Futures.",
    no_args_is_help=True,
)
console = Console()


@app.command("init-synthetic")
def init_synthetic(
    out: Path = typer.Option(..., "--out", help="Output directory for synthetic staged parquet store"),
    n_symbols: int = typer.Option(12, "--symbols"),
    n_bars: int = typer.Option(1800, "--bars"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Generate a synthetic multi-regime Binance perpetual futures dataset with planted alpha."""
    const = load_constitution()
    store = generate_synthetic_perp_dataset(
        output_dir=out,
        venue="BINANCE",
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


@app.command("ingest-binance")
def ingest_binance(
    symbols: str | None = typer.Option(
        None,
        "--symbols",
        help="Comma-separated Binance USD-M perpetual symbols (overrides --preset)",
    ),
    preset: str = typer.Option(
        "default",
        "--preset",
        help="Universe preset when --symbols and --top-n are omitted: default (16) or extended (30)",
    ),
    top_n: int | None = typer.Option(
        None,
        "--top-n",
        help="Select top-N live liquid USDT perps by 24h volume",
    ),
    tradfi_n: int | None = typer.Option(
        None,
        "--tradfi-n",
        help="Select top-N Binance TRADIFI_PERPETUAL equity/ETF/commodity contracts",
    ),
    crypto_n: int | None = typer.Option(
        None,
        "--crypto-n",
        help="Select top-N Binance crypto perpetual contracts (paired with --tradfi-n)",
    ),
    start: str = typer.Option("2024-06", "--start", help="Start month (YYYY-MM)"),
    end: str = typer.Option("2025-11", "--end", help="End month (YYYY-MM)"),
    interval: str = typer.Option("4h", "--interval", help="Bar interval (15m, 1h, 4h, 1d)"),
    out: Path = typer.Option(..., "--out", help="Output directory for staged parquet store"),
    cache_dir: Path | None = typer.Option(None, "--cache-dir", help="Optional ZIP archive cache directory"),
    rest_tail: bool = typer.Option(True, "--rest-tail/--no-rest-tail", help="Fetch tail via REST if needed"),
    max_workers: int = typer.Option(6, "--workers", help="Concurrent download threads"),
) -> None:
    """Fetch multi-month Binance USD-M Futures history via Vision archives + paginated REST (no API key)."""
    ingestor = BinanceFuturesIngestor()
    asset_classes: dict[str, str] | None = None
    if symbols:
        sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    elif tradfi_n is not None or crypto_n is not None:
        sym_list, asset_classes = ingestor.fetch_multi_asset_universe(
            tradfi_n=tradfi_n or 0,
            crypto_n=crypto_n or 0,
            min_24h_quote_volume_usd=2_000_000.0,
        )
    elif top_n is not None:
        sym_list = ingestor.fetch_top_volume_symbols(top_n=top_n)
    elif preset.lower() == "extended":
        sym_list = list(EXTENDED_BINANCE_UNIVERSE)
    elif preset.lower() == "default":
        sym_list = list(DEFAULT_BINANCE_UNIVERSE)
    else:
        raise typer.BadParameter("preset must be 'default' or 'extended'")
    console.print(f"Fetching {len(sym_list)} Binance symbols ({start} .. {end}, {interval})...")
    df = ingestor.fetch_history_range(
        symbols=sym_list,
        interval=interval,
        start_month=start,
        end_month=end,
        include_rest_tail=rest_tail,
        cache_dir=cache_dir,
        max_workers=max_workers,
    )
    store = StageStore.materialize(df, output_dir=out, venue="BINANCE", bar_interval=interval)
    if asset_classes is not None:
        (store.root_dir / "asset_classes.json").write_text(
            json.dumps(asset_classes, indent=2, sort_keys=True), encoding="utf-8"
        )
    manifest = store.load_manifest()
    table = Table(title="Binance Historical Dataset Materialized")
    table.add_column("Split")
    table.add_column("Rows", justify="right")
    table.add_column("Bars", justify="right")
    table.add_column("SHA-256 (prefix)")
    for name, meta in manifest.splits.items():
        table.add_row(name, str(meta.row_count), str(meta.n_bars), meta.sha256[:16])
    console.print(table)
    console.print(f"[green]Total rows:[/green] {df.height} -> {store.root_dir}")


@app.command("run-loop")
def run_loop(
    data_dir: Path = typer.Option(..., "--data-dir"),
    campaign_dir: Path = typer.Option(..., "--campaign-dir"),
    proposer: str = typer.Option("heuristic", "--proposer", help="heuristic or llm"),
    auditor: str = typer.Option("mock", "--auditor", help="mock or llm"),
    campaign_id: str | None = typer.Option(None, "--campaign-id"),
    constitution: Path | None = typer.Option(None, "--constitution", help="Path to constitution YAML"),
) -> None:
    """Run bounded Discovery -> Shortlist -> Validation R&D loop (stops at holdout_ready)."""
    const = load_constitution(constitution)
    venue_cfg = load_venue("BINANCE")
    store = StageStore(data_dir)

    if proposer.lower() == "heuristic":
        prop = HeuristicEvolutionProposer()
    elif proposer.lower() == "llm":
        prop = OpenAICompatibleProposer()
    else:
        raise typer.BadParameter("proposer must be 'heuristic' or 'llm'")

    if auditor.lower() == "mock":
        aud = MockSemanticAuditor()
    elif auditor.lower() == "llm":
        aud = LLMSemanticAuditor()
    else:
        raise typer.BadParameter("auditor must be 'mock' or 'llm'")

    loop = BoundedResearchLoop(
        stage_store=store,
        campaign_dir=campaign_dir,
        constitution=const,
        venue_cfg=venue_cfg,
        proposer=prop,
        auditor=aud,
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
    constitution: Path | None = typer.Option(None, "--constitution", help="Path to constitution YAML"),
) -> None:
    """Irreversibly unlock the one-use holdout stage and export research-only finding JSON."""
    const = load_constitution(constitution)
    venue_cfg = load_venue("BINANCE")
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
    execution_mode: str = typer.Option("market", "--execution-mode", help="market or post_only_ioc"),
    max_symbols: int = typer.Option(8, "--max-symbols"),
    max_bars: int = typer.Option(120, "--max-bars"),
    expected_positions: Path | None = typer.Option(None, "--expected-positions"),
    constitution: Path | None = typer.Option(None, "--constitution", help="Path to constitution YAML"),
) -> None:
    """Run event-driven NautilusTrader BacktestEngine precision verification."""
    const = load_constitution(constitution)
    venue_cfg = load_venue("BINANCE")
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
        execution_mode=execution_mode,
        expected_positions_path=str(expected_positions) if expected_positions else None,
    )
    table = Table(title=f"NautilusTrader Parity Report ({report.venue})")
    table.add_column("Field")
    table.add_column("Value")
    for k, v in report.model_dump().items():
        table.add_row(k, str(v))
    console.print(table)


@app.command("run-live")
def run_live(
    expr: str = typer.Option(..., "--expr", help="Certified causal DSL expression"),
    symbols: str = typer.Option("BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT", "--symbols"),
    execution_mode: str = typer.Option("post_only_ioc", "--execution-mode", help="market or post_only_ioc"),
    expected_positions: Path = typer.Option(Path("./runtime_state/expected_positions.json"), "--expected-positions"),
    testnet: bool = typer.Option(True, "--testnet/--mainnet"),
    validate_only: bool = typer.Option(False, "--validate-only", help="Validate TradingNodeConfig and exit"),
    constitution: Path | None = typer.Option(None, "--constitution", help="Path to constitution YAML"),
) -> None:
    """Build (and optionally run) a NautilusTrader live TradingNode on Binance USD-M Futures."""
    const = load_constitution(constitution)
    sym_list = tuple(s.strip().upper() for s in symbols.split(",") if s.strip())
    strat_cfg = CrossSectionalPerpConfig(
        venue="BINANCE",
        symbols=sym_list,
        bar_step_minutes=const.bar_step_minutes,
        factor_expression=expr,
        rebalance_every_bars=const.portfolio.rebalance_every_bars,
        target_annual_vol=const.portfolio.target_annual_vol,
        max_gross_leverage=const.portfolio.max_gross_leverage,
        max_single_weight=const.portfolio.max_single_weight,
        long_short_quantile=const.portfolio.long_short_quantile,
        vol_lookback_bars=const.portfolio.vol_lookback_bars,
        weighting_scheme=const.portfolio.weighting_scheme,
        asset_vol_lookback_bars=const.portfolio.asset_vol_lookback_bars,
        execution_mode=execution_mode,
        expected_positions_path=str(expected_positions),
    )

    if validate_only:
        summary = validate_live_setup(strat_cfg, testnet=testnet)
        console.print_json(json.dumps(summary, indent=2))
        return

    node = build_binance_trading_node(strat_cfg, testnet=testnet)
    try:
        node.run()
    finally:
        node.dispose()


@app.command("run-watchdog")
def run_watchdog(
    venue: str = typer.Option("MOCK", "--venue", help="MOCK or BINANCE"),
    dry_run: bool = typer.Option(True, "--dry-run/--live"),
    once: bool = typer.Option(False, "--once"),
    state_path: Path = typer.Option(Path("./runtime_state/watchdog_state.json"), "--state-path"),
    expected_positions: Path | None = typer.Option(None, "--expected-positions"),
    testnet: bool = typer.Option(True, "--testnet/--mainnet"),
    constitution: Path | None = typer.Option(None, "--constitution", help="Path to constitution YAML"),
) -> None:
    """Run the standalone Kill Switch risk watchdog independent of the trading engine."""
    const = load_constitution(constitution)
    v = venue.upper()
    if v == "MOCK":
        client = MockWatchdogVenueClient()
    elif v in {"BINANCE", "BINANCE_FUTURES"}:
        client = BinanceFuturesWatchdogClient(testnet=testnet)
    else:
        raise typer.BadParameter(f"Unsupported venue: {venue}. Use MOCK or BINANCE (Hyperliquid deferred).")

    daemon = KillSwitchDaemon(
        venue_client=client,
        config=const.watchdog,
        state_path=state_path,
        expected_positions_path=expected_positions,
        dry_run=dry_run,
    )
    if once:
        actions = daemon.evaluate_once()
        for a in actions:
            console.print(f"[{a.severity.upper()}] {a.trigger}: {a.detail} -> {a.action_taken}")
    else:
        console.print(f"Starting watchdog for {v} (dry_run={dry_run}, poll={const.watchdog.poll_interval_sec}s)")
        daemon.run_forever()


@app.command("init-campaign")
def init_campaign(
    data_dir: Path = typer.Option(..., "--data-dir"),
    campaign_dir: Path = typer.Option(..., "--campaign-dir"),
    campaign_id: str | None = typer.Option(None, "--campaign-id"),
    constitution: Path | None = typer.Option(None, "--constitution", help="Path to constitution YAML"),
) -> None:
    """Initialize a keyless agent-driven research campaign and emit Discovery-only diagnostics."""
    const = load_constitution(constitution)
    venue_cfg = load_venue("BINANCE")
    store = StageStore(data_dir)
    session = AgentCampaignSession(
        stage_store=store,
        campaign_dir=campaign_dir,
        constitution=const,
        venue_cfg=venue_cfg,
        campaign_id=campaign_id,
    )
    diag = session.init_campaign()
    console.print_json(diag.model_dump_json(indent=2))


@app.command("step-trial")
def step_trial(
    data_dir: Path = typer.Option(..., "--data-dir"),
    campaign_dir: Path = typer.Option(..., "--campaign-dir"),
    name: str = typer.Option(..., "--name", help="Short unique factor name"),
    expr: str = typer.Option(..., "--expr", help="Strictly causal DSL expression"),
    hypothesis: str = typer.Option(..., "--hypothesis", help="Falsifiable economic hypothesis"),
    rationale: str = typer.Option(..., "--rationale", help="Market microstructure rationale"),
    json_out: bool = typer.Option(False, "--json-out", help="Print structured JSON result"),
    constitution: Path | None = typer.Option(None, "--constitution", help="Path to constitution YAML"),
) -> None:
    """Submit a single agent-proposed factor hypothesis strictly against Discovery."""
    const = load_constitution(constitution)
    venue_cfg = load_venue("BINANCE")
    store = StageStore(data_dir)
    session = AgentCampaignSession(
        stage_store=store,
        campaign_dir=campaign_dir,
        constitution=const,
        venue_cfg=venue_cfg,
    )
    result = session.step_trial(
        name=name,
        expression=expr,
        hypothesis=hypothesis,
        economic_rationale=rationale,
    )
    if json_out:
        console.print_json(result.model_dump_json(indent=2))
        return

    console.print(
        f"[bold]{result.status.upper()}[/bold] trial={result.trial_num} "
        f"name={result.name} remaining={result.remaining_budget}"
    )
    if result.reason:
        console.print(f"Reason: {result.reason}")
    if result.breaker_reason:
        console.print(f"[red]Breaker:[/red] {result.breaker_reason}")
    if result.verdict:
        m = result.verdict.metrics
        console.print(
            f"  Sharpe={m['base_net_sharpe']:.3f} | 2xCostSR={m['elevated_net_sharpe']:.3f} | "
            f"Beta={m['btc_beta']:.3f} | DSR={m['dsr_prob']:.3f} | "
            f"Turnover={m['avg_turnover']:.3f} | Funding={m['funding_pnl']:.4f} | Cost={m['cost_total']:.4f}"
        )
        if result.verdict.failed_gates:
            console.print(f"  Failed: {', '.join(result.verdict.failed_gates)}")


@app.command("finalize-discovery")
def finalize_discovery(
    data_dir: Path = typer.Option(..., "--data-dir"),
    campaign_dir: Path = typer.Option(..., "--campaign-dir"),
    constitution: Path | None = typer.Option(None, "--constitution", help="Path to constitution YAML"),
) -> None:
    """Close Discovery, compute CSCV/PBO, freeze shortlist, and evaluate Validation (never opens Holdout)."""
    const = load_constitution(constitution)
    venue_cfg = load_venue("BINANCE")
    store = StageStore(data_dir)
    session = AgentCampaignSession(
        stage_store=store,
        campaign_dir=campaign_dir,
        constitution=const,
        venue_cfg=venue_cfg,
    )
    summary = session.finalize_discovery()
    console.print_json(summary.model_dump_json(indent=2))


@app.command("campaign-status")
def campaign_status(
    campaign_dir: Path = typer.Option(..., "--campaign-dir"),
    data_dir: Path = typer.Option(Path("./data/binance_30_24m"), "--data-dir"),
    constitution: Path | None = typer.Option(None, "--constitution", help="Path to constitution YAML"),
) -> None:
    """Verify ledger chain and display current agent campaign status and ExperienceMemory summary."""
    const = load_constitution(constitution)
    venue_cfg = load_venue("BINANCE")
    store = StageStore(data_dir)
    session = AgentCampaignSession(
        stage_store=store,
        campaign_dir=campaign_dir,
        constitution=const,
        venue_cfg=venue_cfg,
    )
    console.print_json(json.dumps(session.get_status(), indent=2))


@app.command("run-shadow")
def run_shadow(
    expr: str = typer.Option("neg(cs_rank(ts_mean(funding_rate, 72)))", "--expr"),
    name: str = typer.Option("funding_carry_slow_72", "--name"),
    symbols: str | None = typer.Option(None, "--symbols", help="Comma-separated Binance symbols"),
    top_n: int = typer.Option(
        30,
        "--top-n",
        help="Dynamic top-N liquid USDT perps (default: 30; bypassed if --symbols or --preset is set)",
    ),
    vol_days: int = typer.Option(
        14,
        "--vol-days",
        help="Rolling median daily volume window in days for Top-N ranking (1 = 24h ticker)",
    ),
    hysteresis: int = typer.Option(
        5,
        "--hysteresis",
        help="Rank buffer above top-N to retain incumbent universe members",
    ),
    tradfi_n: int | None = typer.Option(
        None,
        "--tradfi-n",
        help="Multi-asset mode: top-N Binance TRADIFI_PERPETUAL equity/ETF/commodity contracts",
    ),
    crypto_n: int | None = typer.Option(
        None,
        "--crypto-n",
        help="Multi-asset mode: top-N Binance crypto perpetual contracts (paired with --tradfi-n)",
    ),
    tradfi_expr: str | None = typer.Option(
        None,
        "--tradfi-expr",
        help="Optional independent factor expression for the tradfi sleeve",
    ),
    crypto_expr: str | None = typer.Option(
        None,
        "--crypto-expr",
        help="Optional independent factor expression for the crypto sleeve",
    ),
    preset: str | None = typer.Option(
        None,
        "--preset",
        help="Optional static preset: default (16) or extended (30)",
    ),
    shadow_dir: Path = typer.Option(Path("./shadow_runs/default"), "--shadow-dir"),
    constitution: Path | None = typer.Option(None, "--constitution", help="Path to constitution YAML"),
    certified_sharpe: float = typer.Option(1.38, "--certified-sharpe"),
    initial_capital: float = typer.Option(100_000.0, "--initial-capital"),
    min_order_usd: float = typer.Option(5.0, "--min-order-usd", help="Minimum trade/position notional in USD"),
    expected_positions: Path | None = typer.Option(None, "--expected-positions"),
    once: bool = typer.Option(False, "--once"),
    poll_sec: int = typer.Option(60, "--poll-sec"),
) -> None:
    """Run keyless Binance Mainnet shadow/paper mode on real public data & bookTicker spreads."""
    const = load_constitution(constitution)
    venue_cfg = load_venue("BINANCE")
    dynamic_top_n: int | None = None
    dyn_tradfi_n: int | None = None
    dyn_crypto_n: int | None = None
    if symbols:
        sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    elif tradfi_n is not None or crypto_n is not None:
        dyn_tradfi_n = tradfi_n or 0
        dyn_crypto_n = crypto_n or 0
        if dyn_tradfi_n + dyn_crypto_n < 4:
            raise typer.BadParameter("tradfi_n + crypto_n must be >= 4")
        sym_list = []
    elif preset is not None:
        if preset.lower() == "extended":
            sym_list = list(EXTENDED_BINANCE_UNIVERSE)
        elif preset.lower() == "default":
            sym_list = list(DEFAULT_BINANCE_UNIVERSE)
        else:
            raise typer.BadParameter("preset must be 'default' or 'extended'")
    else:
        if top_n < 4:
            raise typer.BadParameter("top_n must be >= 4")
        sym_list = []
        dynamic_top_n = top_n

    sleeve_factors_override: dict[str, str] = {}
    if tradfi_expr:
        sleeve_factors_override["tradfi"] = tradfi_expr
    if crypto_expr:
        sleeve_factors_override["crypto"] = crypto_expr

    runner = MainnetShadowRunner(
        strategy_name=name,
        factor_expression=expr,
        symbols=sym_list,
        top_n=dynamic_top_n,
        tradfi_n=dyn_tradfi_n,
        crypto_n=dyn_crypto_n,
        sleeve_factors=sleeve_factors_override or None,
        volume_window_days=vol_days,
        hysteresis_buffer=hysteresis,
        min_order_notional_usd=min_order_usd,
        constitution=const,
        venue_cfg=venue_cfg,
        shadow_dir=shadow_dir,
        certified_sharpe=certified_sharpe,
        initial_capital=initial_capital,
        expected_positions_path=expected_positions,
    )
    if once:
        report = runner.step_once()
        console.print_json(report.model_dump_json(indent=2))
    else:
        if dyn_tradfi_n is not None or dyn_crypto_n is not None:
            console.print(
                f"Starting Mainnet shadow runner '{name}' for multi-asset universe (tradfi={dyn_tradfi_n or 0}, crypto={dyn_crypto_n or 0}, med={vol_days}d, hysteresis=+{hysteresis}, poll={poll_sec}s)"
            )
        elif dynamic_top_n is not None:
            console.print(
                f"Starting Mainnet shadow runner '{name}' for top-{dynamic_top_n} dynamic liquid universe (med={vol_days}d, hysteresis=+{hysteresis}, poll={poll_sec}s)"
            )
        else:
            console.print(
                f"Starting Mainnet shadow runner '{name}' for {len(sym_list)} symbols (poll={poll_sec}s)"
            )
        runner.run_forever(poll_interval_sec=poll_sec)


@app.command("ingest-tradfi")
def ingest_tradfi(
    out: Path = typer.Option(..., "--out", help="Output directory for staged daily parquet store"),
    range_str: str = typer.Option("10y", "--range", help="Yahoo Finance lookback range (e.g. 5y, 10y, max)"),
    symbols: str | None = typer.Option(
        None,
        "--symbols",
        help="Optional comma-separated Binance symbol subset (defaults to all 42 TradFi symbols)",
    ),
    max_workers: int = typer.Option(8, "--workers", help="Concurrent download threads"),
) -> None:
    """Fetch keyless multi-year daily adjusted TradFi history mapped to Binance TRADIFI_PERPETUAL symbols."""
    if symbols:
        wanted = [s.strip().upper() for s in symbols.split(",") if s.strip()]
        unknown = [s for s in wanted if s not in DEFAULT_TRADFI_SYMBOL_MAP]
        if unknown:
            raise typer.BadParameter(f"Unknown TradFi symbols: {unknown}")
        sym_map = {s: DEFAULT_TRADFI_SYMBOL_MAP[s] for s in wanted}
    else:
        sym_map = dict(DEFAULT_TRADFI_SYMBOL_MAP)

    console.print(f"Fetching {len(sym_map)} TradFi symbols from Yahoo Finance (range={range_str}, 1d)...")
    ingestor = YahooTradFiIngestor()
    df = ingestor.fetch_universe(symbol_map=sym_map, range_str=range_str, max_workers=max_workers)
    store = StageStore.materialize(df, output_dir=out, venue="BINANCE", bar_interval="1d")
    manifest = store.load_manifest()
    table = Table(title="TradFi Historical Dataset Materialized (1d)")
    table.add_column("Split")
    table.add_column("Rows", justify="right")
    table.add_column("Bars", justify="right")
    table.add_column("SHA-256 (prefix)")
    for name, meta in manifest.splits.items():
        table.add_row(name, str(meta.row_count), str(meta.n_bars), meta.sha256[:16])
    console.print(table)
    console.print(f"[green]Total rows:[/green] {df.height} -> {store.root_dir}")


if __name__ == "__main__":
    app()
