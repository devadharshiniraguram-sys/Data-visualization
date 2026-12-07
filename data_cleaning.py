"""
data_cleaning.py
Provides missing value inspection, duplicate detection, and configurable cleaning pipelines.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column missing values breakdown sorted by missing count descending."""
    total_rows = len(df)
    records = []
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        missing_pct = (missing_count / total_rows * 100.0) if total_rows > 0 else 0.0
        records.append(
            {
                "Column": col,
                "Data Type": str(df[col].dtype),
                "Missing Count": missing_count,
                "Missing %": round(missing_pct, 2),
                "Non-Null Count": total_rows - missing_count,
                "Unique Values": int(df[col].nunique(dropna=True)),
            }
        )
    summary = pd.DataFrame(records)
    return summary.sort_values(by="Missing Count", ascending=False).reset_index(drop=True)


def get_duplicate_summary(df: pd.DataFrame) -> Dict[str, object]:
    """Return duplicate count, percentage, and sample duplicate rows."""
    dup_mask = df.duplicated(keep=False)
    dup_exact_count = int(df.duplicated(keep="first").sum())
    total_rows = len(df)
    dup_pct = (dup_exact_count / total_rows * 100.0) if total_rows > 0 else 0.0
    return {
        "duplicate_count": dup_exact_count,
        "duplicate_pct": round(dup_pct, 2),
        "duplicate_rows_preview": df[dup_mask].head(50),
    }


def _fill_series_mode(series: pd.Series, fallback: str = "Unknown") -> pd.Series:
    """Fill missing values in a series using its mode, or a fallback value."""
    modes = series.mode(dropna=True)
    fill_val = modes.iloc[0] if not modes.empty else fallback
    return series.fillna(fill_val)


def clean_dataset(
    df: pd.DataFrame,
    drop_columns: Optional[List[str]] = None,
    trim_whitespace: bool = False,
    standardize_column_names: bool = False,
    drop_duplicates: bool = False,
    missing_strategy: str = "Keep as is",
    missing_drop_threshold_pct: float = 50.0,
    custom_fill_value: str = "Unknown",
    numeric_fill_custom: Optional[float] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Apply selected data-cleaning operations to a copy of the DataFrame.

    Returns:
        (cleaned_df, action_log)
    """
    cleaned = df.copy()
    log: List[str] = []

    # 1. Drop user-selected columns
    if drop_columns:
        valid_drops = [c for c in drop_columns if c in cleaned.columns]
        if valid_drops:
            cleaned = cleaned.drop(columns=valid_drops)
            log.append(f"Dropped {len(valid_drops)} column(s): {', '.join(valid_drops)}.")

    # 2. Trim whitespace in text columns
    if trim_whitespace:
        text_cols = cleaned.select_dtypes(include=["object", "string"]).columns
        trimmed_cols = 0
        for col in text_cols:
            cleaned[col] = cleaned[col].apply(
                lambda x: x.strip() if isinstance(x, str) else x
            )
            cleaned[col] = cleaned[col].replace("", np.nan)
            trimmed_cols += 1
        if trimmed_cols > 0:
            log.append(f"Trimmed leading/trailing whitespace across {trimmed_cols} text column(s).")

    # 3. Standardize column names
    if standardize_column_names:
        new_cols = []
        seen: Dict[str, int] = {}
        for col in cleaned.columns:
            norm = re.sub(r"[^0-9a-zA-Z]+", "_", str(col).strip().lower()).strip("_")
            norm = norm or "column"
            if norm in seen:
                seen[norm] += 1
                norm = f"{norm}_{seen[norm]}"
            else:
                seen[norm] = 0
            new_cols.append(norm)
        cleaned.columns = new_cols
        log.append("Standardized column names to lowercase snake_case.")

    # 4. Handle missing values
    before_missing = int(cleaned.isna().sum().sum())
    before_rows = len(cleaned)
    before_cols = cleaned.shape[1]

    if missing_strategy == "Drop rows with any missing values":
        cleaned = cleaned.dropna()
        removed = before_rows - len(cleaned)
        log.append(f"Dropped {removed:,} row(s) containing missing values.")

    elif missing_strategy == "Drop columns above missing % threshold":
        if len(cleaned) > 0:
            missing_pct = cleaned.isna().mean() * 100.0
            cols_to_drop = missing_pct[missing_pct > missing_drop_threshold_pct].index.tolist()
            if cols_to_drop:
                cleaned = cleaned.drop(columns=cols_to_drop)
                log.append(
                    f"Dropped {len(cols_to_drop)} column(s) with > {missing_drop_threshold_pct:.0f}% missing: "
                    f"{', '.join(cols_to_drop)}."
                )
            else:
                log.append(f"No columns exceeded {missing_drop_threshold_pct:.0f}% missing threshold.")

    elif missing_strategy in (
        "Fill numeric with Mean, categorical with Mode",
        "Fill numeric with Median, categorical with Mode",
    ):
        use_median = "Median" in missing_strategy
        num_cols = cleaned.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if cleaned[col].isna().any():
                val = cleaned[col].median() if use_median else cleaned[col].mean()
                if pd.notna(val):
                    cleaned[col] = cleaned[col].fillna(val)

        other_cols = [c for c in cleaned.columns if c not in num_cols]
        for col in other_cols:
            if cleaned[col].isna().any():
                if pd.api.types.is_datetime64_any_dtype(cleaned[col]):
                    cleaned[col] = cleaned[col].ffill().bfill()
                else:
                    cleaned[col] = _fill_series_mode(cleaned[col], fallback="Unknown")

        filled = before_missing - int(cleaned.isna().sum().sum())
        stat_label = "median" if use_median else "mean"
        log.append(f"Filled {filled:,} missing value(s) using {stat_label} (numeric) and mode (categorical).")

    elif missing_strategy == "Fill all with Custom Value":
        num_cols = cleaned.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if cleaned[col].isna().any() and numeric_fill_custom is not None:
                cleaned[col] = cleaned[col].fillna(numeric_fill_custom)
        for col in cleaned.columns:
            if col not in num_cols and cleaned[col].isna().any():
                if pd.api.types.is_datetime64_any_dtype(cleaned[col]):
                    cleaned[col] = cleaned[col].ffill().bfill()
                else:
                    cleaned[col] = cleaned[col].fillna(custom_fill_value)
        filled = before_missing - int(cleaned.isna().sum().sum())
        log.append(f"Filled {filled:,} missing value(s) with custom value(s).")

    elif missing_strategy == "Forward Fill (ffill)":
        cleaned = cleaned.ffill().bfill()
        filled = before_missing - int(cleaned.isna().sum().sum())
        log.append(f"Applied forward fill (with backfill fallback) to resolve {filled:,} missing value(s).")

    elif missing_strategy == "Backward Fill (bfill)":
        cleaned = cleaned.bfill().ffill()
        filled = before_missing - int(cleaned.isna().sum().sum())
        log.append(f"Applied backward fill (with forward-fill fallback) to resolve {filled:,} missing value(s).")

    # 5. Remove duplicate rows (after missing handling/trimming so newly identical rows are caught)
    if drop_duplicates:
        pre_dup_rows = len(cleaned)
        cleaned = cleaned.drop_duplicates()
        removed_dups = pre_dup_rows - len(cleaned)
        log.append(f"Removed {removed_dups:,} duplicate record(s).")

    cleaned = cleaned.reset_index(drop=True)

    if not log:
        log.append("No cleaning transformations were applied (dataset unchanged).")
    else:
        log.append(
            f"Final cleaned shape: {len(cleaned):,} rows x {cleaned.shape[1]} columns "
            f"(started with {before_rows:,} rows x {before_cols} columns)."
        )

    return cleaned, log
