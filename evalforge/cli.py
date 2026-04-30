"""Command-line interface for evalforge."""

from __future__ import annotations

from pathlib import Path

import click

from evalforge.analysis.comparison import compare_runs, format_comparison_table
from evalforge.analysis.regression import detect_regressions
from evalforge.analysis.reports import generate_report, save_report
from evalforge.core.config import EvalConfig
from evalforge.storage.backend import ResultStore


@click.group()
@click.version_option(package_name="evalforge")
def cli() -> None:
    """evalforge — A scalable ML model evaluation engine."""


@cli.command()
@click.argument("config_path", type=click.Path(exists=True))
@click.option("--db", default="evalforge_results.db", help="Path to results database.")
@click.option("--sequential", is_flag=True, help="Run evaluations sequentially (for debugging).")
def run(config_path: str, db: str, sequential: bool) -> None:
    """Run an evaluation suite from a YAML config file."""
    config = EvalConfig.from_yaml(config_path)
    store = ResultStore(db)

    from evalforge.core.runner import Runner

    runner = Runner(config, store=store)
    click.echo(f"Starting evaluation run: {runner.run_id}")
    click.echo(f"  Models: {[m.name for m in config.models]}")
    click.echo(f"  Datasets: {[d.name for d in config.datasets]}")
    click.echo(f"  Metrics: {[m.name for m in config.metrics]}")
    click.echo(f"  Workers: {config.max_workers}")
    click.echo()

    if sequential:
        results = runner.run_sequential()
    else:
        results = runner.run_sync()

    click.echo(f"Completed {len(results)} evaluations:\n")
    for r in results:
        click.echo(f"  {r.model_name}/{r.dataset_name}/{r.metric_name}: {r.value:.4f} ({r.elapsed_seconds:.3f}s)")

    click.echo(f"\nResults saved to {db}")
    store.close()


@cli.command()
@click.argument("run_a")
@click.argument("run_b")
@click.option("--db", default="evalforge_results.db", help="Path to results database.")
@click.option("--threshold", default=1.0, help="Regression threshold percentage.")
def compare(run_a: str, run_b: str, db: str, threshold: float) -> None:
    """Compare two evaluation runs and detect regressions."""
    store = ResultStore(db)

    results_a = store.get_run_results(run_a)
    results_b = store.get_run_results(run_b)

    if not results_a:
        click.echo(f"No results found for run '{run_a}'", err=True)
        raise SystemExit(1)
    if not results_b:
        click.echo(f"No results found for run '{run_b}'", err=True)
        raise SystemExit(1)

    diffs = compare_runs(results_a, results_b)
    table = format_comparison_table(diffs, run_a, run_b)
    click.echo(table)
    click.echo()

    regressions = detect_regressions(results_a, results_b, threshold_pct=threshold)
    flagged = [r for r in regressions if r.is_regression]

    if flagged:
        click.echo(f"REGRESSIONS DETECTED ({len(flagged)}):\n")
        for r in flagged:
            click.echo(f"  {r.summary}")
        raise SystemExit(1)
    else:
        click.echo("No regressions detected.")

    store.close()


@cli.command()
@click.argument("run_id")
@click.option("--db", default="evalforge_results.db", help="Path to results database.")
@click.option("--format", "fmt", type=click.Choice(["markdown", "html"]), default="markdown")
@click.option("--output", "-o", default=None, help="Output file path.")
def report(run_id: str, db: str, fmt: str, output: str | None) -> None:
    """Generate an evaluation report for a run."""
    store = ResultStore(db)
    results = store.get_run_results(run_id)

    if not results:
        click.echo(f"No results found for run '{run_id}'", err=True)
        raise SystemExit(1)

    content = generate_report(run_id, results, fmt=fmt)

    if output:
        path = save_report(content, output)
        click.echo(f"Report saved to {path}")
    else:
        click.echo(content)

    store.close()


@cli.command(name="list")
@click.option("--db", default="evalforge_results.db", help="Path to results database.")
def list_runs(db: str) -> None:
    """List all evaluation runs."""
    store = ResultStore(db)
    run_ids = store.get_run_ids()

    if not run_ids:
        click.echo("No runs found.")
    else:
        click.echo(f"Found {len(run_ids)} run(s):\n")
        for rid in run_ids:
            results = store.get_run_results(rid)
            models = {r["model_name"] for r in results}
            click.echo(f"  {rid}  ({len(results)} results, models: {models})")

    store.close()
