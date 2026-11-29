"""End-to-end analysis of an experiment frame."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ab_test_analyzer.config import Config, DataError
from ab_test_analyzer.corrections import adjust
from ab_test_analyzer.io import metric_columns
from ab_test_analyzer.power import mde_binary, mde_mean
from ab_test_analyzer.srm import SrmResult, srm_test
from ab_test_analyzer.stats import TestResult, two_proportion_test, welch_test
from ab_test_analyzer.variance import cuped_adjust
from ab_test_analyzer.verdict import DISCLAIMER, GuardrailInput, Verdict, decide


@dataclass
class MetricRow:
    """One metric comparison of a treatment against control."""

    metric: str
    kind: str
    role: str
    treatment: str
    n_control: int
    n_treatment: int
    mean_control: float
    mean_treatment: float
    result: TestResult
    p_adjusted: float | None = None


@dataclass
class ExperimentResult:
    """Everything produced by analyze()."""

    control: str
    treatments: list[str]
    primary: str
    config: Config
    raw_counts: dict[str, int]
    counts: dict[str, int]
    srm_result: SrmResult
    rows: list[MetricRow]
    verdict_map: dict[str, Verdict]
    provisional: bool
    mde_current: dict[str, float | None] | None
    cuped_info: dict[str, float] | None
    warnings: list[str] = field(default_factory=list)

    def srm(self) -> SrmResult:
        """Return the sample ratio check."""
        return self.srm_result

    def verdicts(self) -> dict[str, Verdict]:
        """Return the verdict per treatment."""
        return self.verdict_map

    def metrics(self) -> list[MetricRow]:
        """Return all metric comparisons."""
        return self.rows

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary with a stable schema."""
        return {
            "control": self.control,
            "treatments": self.treatments,
            "primary": self.primary,
            "alpha": self.config.alpha,
            "correction": self.config.correction,
            "counts": {"raw": self.raw_counts, "analyzed": self.counts},
            "srm": {
                "chi2": self.srm_result.chi2,
                "df": self.srm_result.df,
                "p_value": self.srm_result.p_value,
                "passed": self.srm_result.passed,
            },
            "verdicts": {
                t: {**asdict(v), "provisional": self.provisional}
                for t, v in self.verdict_map.items()
            },
            "metrics": [
                {
                    "metric": r.metric,
                    "kind": r.kind,
                    "role": r.role,
                    "treatment": r.treatment,
                    "n_control": r.n_control,
                    "n_treatment": r.n_treatment,
                    "mean_control": r.mean_control,
                    "mean_treatment": r.mean_treatment,
                    "test": r.result.test,
                    "diff": r.result.diff,
                    "relative_lift": r.result.relative_lift,
                    "ci_low": r.result.ci_low,
                    "ci_high": r.result.ci_high,
                    "z": r.result.z,
                    "p_value": r.result.p_value,
                    "p_adjusted": r.p_adjusted,
                }
                for r in self.rows
            ],
            "mde_current": self.mde_current,
            "cuped": self.cuped_info,
            "warnings": self.warnings,
            "disclaimer": DISCLAIMER,
        }

    def to_json(self) -> str:
        """Return the result as indented JSON."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    def to_markdown(self) -> str:
        """Return a Markdown report. User ids never appear."""
        from ab_test_analyzer.report import render_markdown

        return render_markdown(self)


def _fmt_stats(values: np.ndarray[Any, Any]) -> tuple[float, float | None]:
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return float(np.mean(values)), sd


def _compare(
    kind: str,
    yc: np.ndarray[Any, Any],
    yt: np.ndarray[Any, Any],
    alpha: float,
    xc: np.ndarray[Any, Any] | None = None,
    xt: np.ndarray[Any, Any] | None = None,
) -> tuple[TestResult, float, float, dict[str, float] | None]:
    if xc is not None and xt is not None:
        y = np.concatenate([yc, yt])
        x = np.concatenate([xc, xt])
        res = cuped_adjust(y, x)
        if res.applied:
            ac, at = res.adjusted[: len(yc)], res.adjusted[len(yc) :]
            mc, sc = _fmt_stats(ac)
            mt, st = _fmt_stats(at)
            info = {"theta": res.theta, "variance_reduction": res.variance_reduction,
                    "correlation": res.correlation}
            raw_mc = float(np.mean(yc))
            result = welch_test(len(yc), mc, sc, len(yt), mt, st, alpha, "Welch z (CUPED)")
            return result, raw_mc, float(np.mean(yt)), info
    if kind == "binary":
        return (
            two_proportion_test(len(yc), int(yc.sum()), len(yt), int(yt.sum()), alpha),
            float(np.mean(yc)),
            float(np.mean(yt)),
            None,
        )
    mc, sc = _fmt_stats(yc)
    mt, st = _fmt_stats(yt)
    return welch_test(len(yc), mc, sc, len(yt), mt, st, alpha), mc, mt, None


def analyze(data: pd.DataFrame, config: Config = Config()) -> ExperimentResult:
    """Analyze a validated experiment frame.

    Args:
        data: Frame from load_experiment().
        config: Analysis settings.

    Returns:
        The full result.

    Raises:
        DataError: On unknown metric or control names or an invalid split.
    """
    warnings: list[str] = []
    raw_counts = {str(k): int(v) for k, v in data["variant"].value_counts().sort_index().items()}
    variants_per_user = data.groupby("user_id")["variant"].nunique()
    multi = variants_per_user[variants_per_user > 1].index
    if len(multi):
        warnings.append(f"{len(multi)} users appear in several variants and were excluded")
        data = data[~data["user_id"].isin(multi)]
    labels = sorted(data["variant"].unique())
    if len(labels) < 2:
        raise DataError("fewer than 2 variants remain after exclusions")
    if config.control is not None:
        if config.control not in labels:
            raise DataError(f"control label '{config.control}' not found; have {labels}")
        control = config.control
    else:
        lower = [v for v in labels if v.lower() == "control"]
        control = lower[0] if lower else labels[0]
        if not lower:
            warnings.append(f"no variant named 'control'; using '{control}' as control")
    treatments = [v for v in labels if v != control]
    if len(treatments) > 1:
        warnings.append(f"{len(treatments)} treatments: {config.correction} correction applied")
    metrics = metric_columns(data)
    primary = config.primary or metrics[0]
    if primary not in metrics:
        raise DataError(f"unknown primary metric '{primary}'; have {metrics}")
    if config.primary is None and len(metrics) > 1:
        warnings.append(f"no primary metric chosen; using '{primary}'")
    for name in config.guardrails:
        if name not in metrics or name == primary:
            raise DataError(f"unknown guardrail metric '{name}'; have {metrics}")
    counts = {v: int((data["variant"] == v).sum()) for v in labels}
    srm_result = srm_test(counts, config.split, config.srm_alpha)
    if not srm_result.passed:
        warnings.append("sample ratio mismatch detected; results are not trustworthy")
    for v, n in counts.items():
        if n < config.min_n_warning:
            warnings.append(f"variant '{v}' has {n} users; normal approximation unreliable")

    rows: list[MetricRow] = []
    cuped_info: dict[str, float] | None = None
    for metric in metrics:
        values = data[metric].to_numpy(dtype=float)
        kind = "binary" if set(np.unique(values)) <= {0.0, 1.0} else "continuous"
        role = "primary" if metric == primary else "guardrail" if metric in config.guardrails else "secondary"
        pre = f"pre_{metric}"
        use_cuped = config.cuped and metric == primary and pre in data.columns
        if config.cuped and metric == primary and not use_cuped:
            warnings.append(f"CUPED requested but column '{pre}' is missing")
        if kind == "continuous" and np.var(values) == 0:
            warnings.append(f"metric '{metric}' has zero variance")
        group = {v: data[data["variant"] == v] for v in labels}
        batch: list[MetricRow] = []
        for t in treatments:
            yc = group[control][metric].to_numpy(dtype=float)
            yt = group[t][metric].to_numpy(dtype=float)
            xc = group[control][pre].to_numpy(dtype=float) if use_cuped else None
            xt = group[t][pre].to_numpy(dtype=float) if use_cuped else None
            res, mc, mt, info = _compare(kind, yc, yt, config.alpha, xc, xt)
            if info is not None and cuped_info is None:
                cuped_info = info
                if abs(info["correlation"]) < 0.05:
                    warnings.append("CUPED covariate is weakly correlated with the metric")
            if use_cuped and info is None:
                warnings.append(f"CUPED skipped for '{metric}': constant covariate")
            if kind == "binary" and min(yc.sum(), len(yc) - yc.sum(), yt.sum(), len(yt) - yt.sum()) < config.min_events_warning:
                warnings.append(f"metric '{metric}' has few events; normal approximation unreliable")
            batch.append(MetricRow(metric, kind, role, t, len(yc), len(yt), mc, mt, res))
        adjusted = adjust([r.result.p_value for r in batch], config.correction)
        for r, p in zip(batch, adjusted, strict=True):
            r.p_adjusted = p
        rows.extend(batch)

    provisional = config.planned_n is not None and min(counts.values()) < config.planned_n
    if provisional:
        warnings.append("planned_n not reached: verdict is provisional; stopping early inflates false positives")
    verdict_map: dict[str, Verdict] = {}
    for t in treatments:
        prim = next(r for r in rows if r.metric == primary and r.treatment == t)
        guards = [
            GuardrailInput(r.metric, r.p_adjusted, r.result.diff, config.guardrails[r.metric])
            for r in rows
            if r.treatment == t and r.role == "guardrail"
        ]
        ci = (
            (prim.result.ci_low, prim.result.ci_high)
            if prim.result.ci_low is not None and prim.result.ci_high is not None
            else None
        )
        verdict_map[t] = decide(
            srm_result.passed, prim.p_adjusted, prim.result.diff, ci,
            prim.mean_control, config.alpha, config.mde, guards,
        )

    first = next(r for r in rows if r.metric == primary)
    n_c, n_t = first.n_control, first.n_treatment
    if first.kind == "binary":
        mde_abs = mde_binary(min(max(first.mean_control, 0.0), 1.0), n_c, n_t, config.alpha, config.power)
    else:
        pooled = data[primary].to_numpy(dtype=float)
        mde_abs = mde_mean(float(np.std(pooled, ddof=1)), n_c, n_t, config.alpha, config.power)
    mde_current: dict[str, float | None] | None = {
        "absolute": mde_abs,
        "relative": mde_abs / first.mean_control if first.mean_control > 0 else None,
    }
    return ExperimentResult(control, treatments, primary, config, raw_counts, counts,
                            srm_result, rows, verdict_map, provisional, mde_current,
                            cuped_info, warnings)
