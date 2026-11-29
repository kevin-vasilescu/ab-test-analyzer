# ab-test-analyzer

Turn raw A/B test data into a trustworthy verdict: sample ratio checks, significance, confidence intervals, guardrails, variance reduction and sample-size plans in one command.

## Why this exists

Common A/B testing mistakes this tool guards against: ignoring sample ratio mismatch (SRM), peeking at p-values, testing many variants without correction, and running underpowered tests.

## Features

- Two-proportion z-test and Welch test (normal approximation, standard library distribution math, no scipy)
- SRM check with a pure-Python chi-square survival function
- Sample-size planning, minimum detectable effect, duration
- Holm, Bonferroni and Benjamini-Hochberg corrections
- CUPED variance reduction
- Guardrail metrics and a verdict per treatment: WIN, LOSS, BLOCKED, FLAT, INCONCLUSIVE, INVALID
- Markdown and JSON reports; user ids never appear in output

## Installation

```bash
pip install git+https://github.com/kevin-vasilescu/ab-test-analyzer.git
```

From source: `pip install -e ".[dev]"`.

## Quickstart (real output)

```text
$ abtest quick binary --control 10000:1000 --treatment 10000:1100
control rate: 0.1000  treatment rate: 0.1100
two-proportion z: diff 0.010000, relative lift 0.1000
CI: [0.001504, 0.018496]
z: 2.3066
p_value: 0.0211
SRM: PASS (chi2 0.000, p_value 1.00e+00)

$ abtest plan --baseline 0.10 --mde 0.10 --daily-users 2000
users per variant: 14749
total users: 29498
minimum days: 15
recommended days: 21

$ abtest srm --observed control=10000,treatment=10500
SRM: FAIL
chi2: 12.1951  df: 1
p_value: 4.79e-04
```

Other commands: `abtest sample --out DIR`, `abtest validate FILE.csv`, `abtest analyze FILE.csv --primary converted --guardrail unsubscribed:up --cuped --format md|json --out PATH`.

## Python API

```python
from ab_test_analyzer import Config, analyze, load_experiment

result = analyze(load_experiment("experiment.csv"), Config(primary="converted"))
print(result.verdicts())
```

## Input format

One row per user: `user_id`, `variant`, optional `timestamp` and `segment`, then metric columns (binary if all values are 0/1). `pre_<metric>` columns are used only for CUPED.

## Privacy

Do not commit real experiment exports. User ids are never printed in reports.

## Limitations

- Fixed-horizon frequentist tests only; peeking invalidates p-values.
- Normal approximation: unreliable for tiny samples or very rare events.
- Per-user metrics only (no ratio metrics, clustering or network effects).
- Confidence intervals are not corrected for multiple comparisons; the relative CI is approximate.
- A p-value is not the probability that a variant is better. A verdict is statistical evidence, not a business decision.

## Not yet implemented

Segments, daily timeline, HTML and XLSX reports, winsorizing, Hypothesis and golden tests, CodeQL, benchmarks and the live demo are planned for later releases.

## Development

```bash
python -m venv .venv && pip install -e ".[dev]"
pytest
```

## License

MIT
