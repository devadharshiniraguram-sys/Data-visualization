"""
data_analysis.py
Performs exploratory data analysis: column classification, descriptive statistics,
mode calculation, correlation analysis, and interactive dashboard filtering.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def classify_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Classify DataFrame columns into numeric, categorical, datetime, and boolean groups."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64", "datetimetz"]).columns.tolist()
    bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()
    categorical_cols = [
        c for c in df.columns if c not in numeric_cols and c not in datetime_cols and c not in bool_cols
    ]
    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
        "boolean": bool_cols,
    }


def compute_numeric_summary(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    """
    Compute comprehensive descriptive statistics for numerical columns:
    count, missing, mean, median, mode, std, min, 25%, 75%, max, and skewness.
    """
    if not numeric_cols:
        return pd.DataFrame()

    rows = []
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            rows.append(
                {
                    "Column": col,
                    "Count": 0,
                    "Missing": int(df[col].isna().sum()),
                    "Mean": np.nan,
                    "Median": np.nan,
                    "Mode": np.nan,
                    "Std Dev": np.nan,
                    "Min": np.nan,
                    "25%": np.nan,
                    "75%": np.nan,
                    "Max": np.nan,
                    "Skewness": np.nan,
                }
            )
            continue

        modes = series.mode()
        mode_val = float(modes.iloc[0]) if not modes.empty else np.nan
        rows.append(
            {
                "Column": col,
                "Count": int(series.count()),
                "Missing": int(df[col].isna().sum()),
                "Mean": round(float(series.mean()), 4),
                "Median": round(float(series.median()), 4),
                "Mode": round(mode_val, 4) if pd.notna(mode_val) else np.nan,
                "Std Dev": round(float(series.std(ddof=1)) if len(series) > 1 else 0.0, 4),
                "Min": round(float(series.min()), 4),
                "25%": round(float(series.quantile(0.25)), 4),
                "75%": round(float(series.quantile(0.75)), 4),
                "Max": round(float(series.max()), 4),
                "Skewness": round(float(series.skew()) if len(series) > 2 else 0.0, 4),
            }
        )

    return pd.DataFrame(rows)


def compute_categorical_summary(df: pd.DataFrame, categorical_cols: List[str]) -> pd.DataFrame:
    """Compute frequency summary for categorical/text columns."""
    if not categorical_cols:
        return pd.DataFrame()

    rows = []
    for col in categorical_cols:
        series = df[col].dropna().astype(str)
        total_non_null = len(series)
        if total_non_null == 0:
            rows.append(
                {
                    "Column": col,
                    "Count": 0,
                    "Missing": int(df[col].isna().sum()),
                    "Unique Categories": 0,
                    "Most Frequent (Mode)": "N/A",
                    "Top Count": 0,
                    "Top Share (%)": 0.0,
                }
            )
            continue

        counts = series.value_counts()
        top_val = str(counts.index[0])
        top_freq = int(counts.iloc[0])
        rows.append(
            {
                "Column": col,
                "Count": total_non_null,
                "Missing": int(df[col].isna().sum()),
                "Unique Categories": int(series.nunique()),
                "Most Frequent (Mode)": top_val[:60],
                "Top Count": top_freq,
                "Top Share (%)": round(top_freq / total_non_null * 100.0, 2),
            }
        )

    return pd.DataFrame(rows)


def compute_correlation_analysis(
    df: pd.DataFrame,
    numeric_cols: List[str],
    method: str = "pearson",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute the correlation matrix and a ranked table of pairwise correlations.

    Returns:
        (corr_matrix, top_pairs_df)
    """
    if len(numeric_cols) < 2:
        return pd.DataFrame(), pd.DataFrame()

    corr_matrix = df[numeric_cols].corr(method=method)
    pairs = []
    cols = corr_matrix.columns.tolist()

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr_matrix.iloc[i, j]
            if pd.notna(val):
                abs_val = abs(float(val))
                strength = (
                    "Strong"
                    if abs_val >= 0.7
                    else "Moderate"
                    if abs_val >= 0.4
                    else "Weak"
                )
                direction = "Positive" if val >= 0 else "Negative"
                pairs.append(
                    {
                        "Feature A": cols[i],
                        "Feature B": cols[j],
                        "Correlation": round(float(val), 4),
                        "Abs Correlation": round(abs_val, 4),
                        "Direction": direction,
                        "Strength": strength,
                    }
                )

    pairs_df = pd.DataFrame(pairs)
    if not pairs_df.empty:
        pairs_df = pairs_df.sort_values(by="Abs Correlation", ascending=False).reset_index(drop=True)

    return corr_matrix, pairs_df


def filter_dataframe(
    df: pd.DataFrame,
    cat_filters: Dict[str, List[str]],
    num_filters: Dict[str, Tuple[float, float]],
    date_filters: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]],
) -> pd.DataFrame:
    """Apply interactive sidebar/dashboard filters to a DataFrame safely."""
    filtered = df.copy()

    for col, selected_vals in cat_filters.items():
        if selected_vals and col in filtered.columns:
            filtered = filtered[filtered[col].astype(str).isin(selected_vals)]

    for col, (low, high) in num_filters.items():
        if col in filtered.columns:
            filtered = filtered[
                filtered[col].isna() | ((filtered[col] >= low) & (filtered[col] <= high))
            ]

    for col, (start_dt, end_dt) in date_filters.items():
        if col in filtered.columns:
            filtered = filtered[
                filtered[col].isna() | ((filtered[col] >= start_dt) & (filtered[col] <= end_dt))
            ]

    return filtered
