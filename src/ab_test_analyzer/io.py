"""Loading and validating experiment CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ab_test_analyzer.config import DataError

RESERVED = ("user_id", "variant", "timestamp", "segment")


def metric_columns(df: pd.DataFrame) -> list[str]:
    """Return metric columns in file order (reserved and pre_ columns excluded)."""
    return [c for c in df.columns if c not in RESERVED and not c.startswith("pre_")]


def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a string-typed frame and return it with numeric metric columns.

    Raises:
        DataError: With row-numbered messages (row 1 is the header).
    """
    if df.empty:
        raise DataError("the file contains no data rows")
    for col in ("user_id", "variant"):
        if col not in df.columns:
            raise DataError(f"missing required column: {col}")
    metrics = metric_columns(df)
    if not metrics:
        raise DataError("no metric column found")
    problems: list[str] = []
    for col in ("user_id", "variant"):
        for i in df.index[df[col].str.strip() == ""][:5]:
            problems.append(f"row {i + 2}: blank {col}")
    out = df.copy()
    numeric_cols = metrics + [c for c in df.columns if c.startswith("pre_")]
    for col in numeric_cols:
        blank = out.index[out[col].str.strip() == ""]
        for i in blank[:5]:
            problems.append(f"row {i + 2}: blank value in '{col}'")
        values = pd.to_numeric(out[col], errors="coerce")
        bad = out.index[values.isna() & (out[col].str.strip() != "")]
        for i in bad[:5]:
            problems.append(f"row {i + 2}: non-numeric value in '{col}'")
        out[col] = values
    if "timestamp" in out.columns:
        parsed = pd.to_datetime(out["timestamp"], errors="coerce", utc=False, format="mixed")
        for i in out.index[parsed.isna()][:5]:
            problems.append(f"row {i + 2}: unparsable timestamp")
    dup = out.index[out.duplicated(["user_id", "variant"], keep="first")]
    for i in dup[:5]:
        problems.append(f"row {i + 2}: duplicate user_id within variant '{out.at[i, 'variant']}'")
    if out["variant"].nunique() < 2:
        problems.append("fewer than 2 variants found")
    if problems:
        raise DataError("\n".join(problems))
    return out


def load_experiment(path: str | Path) -> pd.DataFrame:
    """Read and validate an experiment CSV (one row per user).

    Raises:
        DataError: If the file is unreadable or invalid.
    """
    try:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc
    return validate_frame(raw)
