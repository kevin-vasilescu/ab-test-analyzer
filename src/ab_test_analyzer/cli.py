"""Typer command line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from ab_test_analyzer import __version__
from ab_test_analyzer.analysis import analyze
from ab_test_analyzer.config import Config, DataError
from ab_test_analyzer.io import load_experiment
from ab_test_analyzer.power import experiment_duration, sample_size_binary, sample_size_mean
from ab_test_analyzer.sample_data import generate_sample
from ab_test_analyzer.srm import srm_test
from ab_test_analyzer.stats import TestResult, two_proportion_test, welch_test
from ab_test_analyzer.verdict import DISCLAIMER

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Turn raw A/B test data into a trustworthy verdict.")
quick = typer.Typer(help="Analyze summary numbers without a file.")
app.add_typer(quick, name="quick")


def _fail(message: str) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(1)


def _version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True)] = False,
) -> None:
    """Turn raw A/B test data into a trustworthy verdict."""


def _parse_pairs(text: str, what: str) -> dict[str, float]:
    try:
        return {k.strip(): float(v) for k, v in (p.split("=") for p in text.split(","))}
    except ValueError as exc:
        raise _fail(f"{what} must look like a=1,b=2") from exc


def _parse_parts(text: str, count: int, what: str) -> list[float]:
    parts = text.split(":")
    try:
        if len(parts) != count:
            raise ValueError
        return [float(p) for p in parts]
    except ValueError as exc:
        raise _fail(f"{what} must have {count} colon-separated numbers") from exc


def _print_test(label: str, res: TestResult) -> None:
    def f(v: float | None, spec: str = ".4f") -> str:
        return "n/a" if v is None else format(v, spec)

    typer.echo(f"{label}: diff {f(res.diff, '.6f')}, relative lift {f(res.relative_lift)}")
    typer.echo(f"CI: [{f(res.ci_low, '.6f')}, {f(res.ci_high, '.6f')}]")
    typer.echo(f"z: {f(res.z)}")
    typer.echo(f"p_value: {f(res.p_value)}")


def _print_srm(counts: dict[str, int], alpha: float) -> None:
    res = srm_test(counts, None, alpha)
    typer.echo(f"SRM: {'PASS' if res.passed else 'FAIL'} (chi2 {res.chi2:.3f}, p_value {res.p_value:.2e})")


@quick.command("binary")
def quick_binary(
    control: Annotated[str, typer.Option(help="USERS:CONVERSIONS")],
    treatment: Annotated[str, typer.Option(help="USERS:CONVERSIONS")],
    alpha: float = 0.05,
) -> None:
    """Two-proportion test from summary counts."""
    nc, xc = _parse_parts(control, 2, "--control")
    nt, xt = _parse_parts(treatment, 2, "--treatment")
    if not (0 <= xc <= nc and 0 <= xt <= nt and nc > 0 and nt > 0):
        raise _fail("conversions must be between 0 and users, users > 0")
    typer.echo(f"control rate: {xc / nc:.4f}  treatment rate: {xt / nt:.4f}")
    _print_test("two-proportion z", two_proportion_test(int(nc), int(xc), int(nt), int(xt), alpha))
    _print_srm({"control": int(nc), "treatment": int(nt)}, 0.001)


@quick.command("mean")
def quick_mean(
    control: Annotated[str, typer.Option(help="N:MEAN:SD")],
    treatment: Annotated[str, typer.Option(help="N:MEAN:SD")],
    alpha: float = 0.05,
) -> None:
    """Welch test from summary statistics."""
    nc, mc, sc = _parse_parts(control, 3, "--control")
    nt, mt, st = _parse_parts(treatment, 3, "--treatment")
    typer.echo(f"control mean: {mc:.4f}  treatment mean: {mt:.4f}")
    _print_test("Welch z", welch_test(int(nc), mc, sc, int(nt), mt, st, alpha))
    _print_srm({"control": int(nc), "treatment": int(nt)}, 0.001)


@app.command()
def srm(
    observed: Annotated[str, typer.Option(help="control=10000,treatment=10500")],
    split: Annotated[str | None, typer.Option(help="control=0.5,treatment=0.5")] = None,
    srm_alpha: float = 0.001,
) -> None:
    """Check observed counts against the planned split."""
    counts = {k: int(v) for k, v in _parse_pairs(observed, "--observed").items()}
    try:
        res = srm_test(counts, _parse_pairs(split, "--split") if split else None, srm_alpha)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"SRM: {'PASS' if res.passed else 'FAIL'}")
    typer.echo(f"chi2: {res.chi2:.4f}  df: {res.df}")
    typer.echo(f"p_value: {res.p_value:.2e}")


@app.command()
def plan(
    baseline: Annotated[float, typer.Option(help="Baseline rate or mean")],
    mde: Annotated[float, typer.Option(help="Minimum effect of interest")],
    mde_type: str = "relative",
    metric_type: str = "binary",
    sd: float | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
    variants: int = 2,
    daily_users: int | None = None,
    allocation: float = 1.0,
    bonferroni: bool = False,
) -> None:
    """Plan the sample size and duration of a test."""
    if mde_type not in {"relative", "absolute"} or metric_type not in {"binary", "mean"}:
        typer.echo("error: invalid --mde-type or --metric-type", err=True)
        raise typer.Exit(2)
    try:
        relative = mde_type == "relative"
        if metric_type == "binary":
            n = sample_size_binary(baseline, mde, relative, alpha, power, variants, bonferroni)
        else:
            if sd is None:
                typer.echo("error: --sd is required for mean metrics", err=True)
                raise typer.Exit(2)
            n = sample_size_mean(sd, mde, baseline, relative, alpha, power, variants, bonferroni)
        typer.echo(f"users per variant: {n}")
        typer.echo(f"total users: {n * variants}")
        if daily_users is not None:
            low, rec = experiment_duration(n, variants, daily_users, allocation)
            typer.echo(f"minimum days: {low}")
            typer.echo(f"recommended days: {rec}")
    except ValueError as exc:
        raise _fail(str(exc)) from exc


@app.command()
def validate(path: Path) -> None:
    """Validate an experiment CSV."""
    try:
        df = load_experiment(path)
    except DataError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"OK: {len(df)} rows, {df['variant'].nunique()} variants")


@app.command("analyze")
def analyze_cmd(
    path: Path,
    primary: str | None = None,
    guardrail: Annotated[list[str] | None, typer.Option()] = None,
    control: str | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
    split: str | None = None,
    srm_alpha: float = 0.001,
    correction: str = "holm",
    mde: float | None = None,
    planned_n: int | None = None,
    cuped: bool = False,
    fmt: Annotated[str, typer.Option("--format")] = "md",
    out: Path | None = None,
) -> None:
    """Analyze an experiment CSV and print a verdict."""
    if fmt not in {"md", "json"}:
        typer.echo("error: --format must be md or json", err=True)
        raise typer.Exit(2)
    guards: dict[str, str] = {}
    for item in guardrail or []:
        name, _, direction = item.partition(":")
        guards[name] = direction or "down"
    try:
        cfg = Config(control, primary, guards, alpha, power, correction, srm_alpha,
                     _parse_pairs(split, "--split") if split else None, mde, planned_n, cuped)
        result = analyze(load_experiment(path), cfg)
    except DataError as exc:
        raise _fail(str(exc)) from exc
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    text = result.to_json() if fmt == "json" else result.to_markdown()
    if out is not None:
        out.write_text(text, encoding="utf-8")
    typer.echo(text)
    typer.echo(DISCLAIMER)


@app.command()
def sample(
    out: Annotated[Path, typer.Option(help="Output directory")],
    users: int = 40000,
    days: int = 21,
    seed: int = 42,
    variants: int = 2,
    effect: float = 0.12,
    srm_flag: Annotated[bool, typer.Option("--srm")] = False,
) -> None:
    """Write a deterministic synthetic experiment.csv into a directory."""
    out.mkdir(parents=True, exist_ok=True)
    df = generate_sample(users, days, seed, variants, effect, srm_flag)
    target = out / "experiment.csv"
    df.to_csv(target, index=False, lineterminator="\n")
    typer.echo(f"wrote {target} ({len(df)} users)")
