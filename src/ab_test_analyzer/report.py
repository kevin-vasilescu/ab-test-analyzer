"""Markdown report rendering."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ab_test_analyzer.verdict import DISCLAIMER

if TYPE_CHECKING:
    from ab_test_analyzer.analysis import ExperimentResult


def _f(value: float | None, spec: str = ".4f") -> str:
    return "n/a" if value is None else format(value, spec)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:+.2f}%"


def _table(rows: list[list[str]], header: list[str]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines


def render_markdown(result: ExperimentResult) -> str:
    """Render the result as Markdown (counts only, never user ids)."""
    cfg = result.config
    srm = result.srm_result
    out = ["# A/B test report", ""]
    out.append(f"Control: `{result.control}`. Primary metric: `{result.primary}`. "
               f"Alpha {cfg.alpha}, correction {cfg.correction}.")
    out.append("")
    out.append("## Verdict")
    for t, v in result.verdict_map.items():
        flag = " (provisional)" if result.provisional else ""
        out.append(f"- **{t}**: {v.label}{flag} - {v.reason}")
    out += ["", f"_{DISCLAIMER}_", "", "## Sample ratio check"]
    out.append(f"Result: {'PASS' if srm.passed else 'FAIL'} (chi2 {srm.chi2:.3f}, df {srm.df}, "
               f"p_value {srm.p_value:.3g}, threshold {srm.alpha}).")
    out.append("")
    out += _table([[v, str(result.raw_counts.get(v, 0)), str(n)] for v, n in result.counts.items()],
                  ["Variant", "Raw users", "Analyzed users"])
    header = ["Metric", "Treatment", "Control mean", "Treatment mean", "Lift", "Abs. CI", "p", "Adj. p"]
    for role, title in (("primary", "Primary metric"), ("guardrail", "Guardrails"),
                        ("secondary", "Secondary metrics")):
        sel = [r for r in result.rows if r.role == role]
        if not sel:
            continue
        body = [[r.metric, r.treatment, _f(r.mean_control), _f(r.mean_treatment),
                 _pct(r.result.relative_lift),
                 f"[{_f(r.result.ci_low)}, {_f(r.result.ci_high)}]",
                 _f(r.result.p_value, ".3g"), _f(r.p_adjusted, ".3g")] for r in sel]
        out += ["", f"## {title}", ""] + _table(body, header)
    if result.mde_current:
        m = result.mde_current
        out += ["", "## Minimum detectable effect (approximate)",
                f"At the current sample size: {_f(m['absolute'])} absolute, {_pct(m['relative'])} relative."]
    if result.cuped_info:
        c = result.cuped_info
        out += ["", f"CUPED: theta {c['theta']:.4f}, variance reduction {c['variance_reduction']:.1%}."]
    if result.warnings:
        out += ["", "## Warnings"] + [f"- {w}" for w in dict.fromkeys(result.warnings)]
    out += ["", "## Assumptions and limitations",
            "Two-sided, fixed-horizon tests with a normal approximation. Peeking at results "
            "invalidates p-values. Confidence intervals are not corrected for multiple "
            "comparisons; the relative interval is approximate. Metrics are not corrected "
            "against each other.", ""]
    return "\n".join(out)
