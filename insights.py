"""
insights.py
Generates automated plain-English insights and a downloadable business storytelling report.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def generate_automated_insights(df: pd.DataFrame) -> List[Dict[str, str]]:
    """
    Analyze the dataset automatically and produce structured business insights.

    Each insight dict contains: category, title, detail, severity ('info' | 'positive' | 'warning').
    """
    insights: List[Dict[str, str]] = []
    if df.empty:
        return [
            {
                "category": "Dataset Status",
                "title": "No Data Available",
                "detail": "The current dataset or filtered view has 0 rows.",
                "severity": "warning",
            }
        ]

    rows, cols = df.shape
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    dt_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64", "datetimetz"]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols and c not in dt_cols]

    # 1. Data quality: missing values & duplicates
    missing_total = int(df.isna().sum().sum())
    dup_total = int(df.duplicated().sum())
    if missing_total > 0:
        worst_col = df.isna().sum().idxmax()
        worst_pct = df[worst_col].isna().mean() * 100.0
        insights.append(
            {
                "category": "Data Health",
                "title": "Missing Values Detected",
                "detail": (
                    f"The dataset contains {missing_total:,} missing cell(s). "
                    f"'{worst_col}' has the highest missing rate at {worst_pct:.1f}%."
                ),
                "severity": "warning",
            }
        )
    else:
        insights.append(
            {
                "category": "Data Health",
                "title": "Complete Dataset (Zero Missing Values)",
                "detail": f"All {rows:,} rows and {cols} columns are 100% populated with no missing values.",
                "severity": "positive",
            }
        )

    if dup_total > 0:
        insights.append(
            {
                "category": "Data Health",
                "title": "Duplicate Records Found",
                "detail": f"Detected {dup_total:,} exact duplicate row(s) ({dup_total / rows * 100:.1f}% of records). Consider removing them in Data Cleaning.",
                "severity": "warning",
            }
        )

    # 2. Highest & lowest performing categories across categorical x numeric pairs
    meaningful_cats = [c for c in cat_cols if 2 <= df[c].nunique(dropna=True) <= 30]
    meaningful_nums = [
        c for c in num_cols
        if df[c].nunique(dropna=True) > 5 and not any(k in c.lower() for k in ("id", "code", "zip"))
    ]
    if not meaningful_nums:
        meaningful_nums = num_cols

    if meaningful_cats and meaningful_nums:
        cat_col = meaningful_cats[0]
        num_col = meaningful_nums[0]
        grouped = df.groupby(cat_col, dropna=True)[num_col].agg(["sum", "mean", "count"]).sort_values(
            by="sum", ascending=False
        )
        if len(grouped) >= 2:
            top_cat = grouped.index[0]
            bot_cat = grouped.index[-1]
            top_sum, top_mean = grouped.iloc[0]["sum"], grouped.iloc[0]["mean"]
            bot_sum, bot_mean = grouped.iloc[-1]["sum"], grouped.iloc[-1]["mean"]
            total_sum = grouped["sum"].sum()
            share = (top_sum / total_sum * 100.0) if total_sum != 0 else 0.0

            insights.append(
                {
                    "category": "Category Performance",
                    "title": f"Top Performer in '{cat_col}'",
                    "detail": (
                        f"'{top_cat}' leads '{num_col}' with a total of {top_sum:,.2f} "
                        f"({share:.1f}% share, average {top_mean:,.2f} across {int(grouped.iloc[0]['count']):,} records)."
                    ),
                    "severity": "positive",
                }
            )
            insights.append(
                {
                    "category": "Category Performance",
                    "title": f"Lowest Performer in '{cat_col}'",
                    "detail": (
                        f"'{bot_cat}' has the lowest total '{num_col}' at {bot_sum:,.2f} "
                        f"(average {bot_mean:,.2f} across {int(grouped.iloc[-1]['count']):,} records)."
                    ),
                    "severity": "info",
                }
            )

    # 3. Trend detection over datetime columns
    if dt_cols and meaningful_nums:
        dt_col = dt_cols[0]
        num_col = meaningful_nums[0]
        ts_df = df[[dt_col, num_col]].dropna().sort_values(by=dt_col)
        if len(ts_df) >= 4:
            # Group by date period to avoid intraday noise
            ts_grouped = ts_df.groupby(dt_col)[num_col].sum().reset_index()
            if len(ts_grouped) >= 3:
                y_vals = ts_grouped[num_col].to_numpy(dtype=float)
                x_idx = np.arange(len(y_vals), dtype=float)
                slope = float(np.polyfit(x_idx, y_vals, 1)[0])
                first_val, last_val = float(y_vals[0]), float(y_vals[-1])
                pct_delta = ((last_val - first_val) / abs(first_val) * 100.0) if first_val != 0 else 0.0
                direction = "increasing" if slope > 0 else "decreasing" if slope < 0 else "stable"
                insights.append(
                    {
                        "category": "Time Trend",
                        "title": f"{direction.capitalize()} Trend in '{num_col}'",
                        "detail": (
                            f"Over '{dt_col}' ({ts_grouped[dt_col].min().strftime('%Y-%m-%d')} to "
                            f"{ts_grouped[dt_col].max().strftime('%Y-%m-%d')}), '{num_col}' shows an {direction} "
                            f"trajectory ({pct_delta:+.1f}% from first to latest period)."
                        ),
                        "severity": "positive" if slope > 0 else "info",
                    }
                )

    # 4. Strongest numeric relationships (correlations)
    if len(num_cols) >= 2:
        corr = df[num_cols].corr()
        best_pair = None
        best_r = 0.0
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                r = corr.iloc[i, j]
                if pd.notna(r) and abs(r) > abs(best_r):
                    best_r = float(r)
                    best_pair = (num_cols[i], num_cols[j])
        if best_pair and abs(best_r) >= 0.3:
            rel_type = "positive" if best_r > 0 else "negative"
            strength = "strong" if abs(best_r) >= 0.7 else "moderate"
            insights.append(
                {
                    "category": "Variable Relationships",
                    "title": f"{strength.capitalize()} {rel_type.capitalize()} Correlation",
                    "detail": (
                        f"'{best_pair[0]}' and '{best_pair[1]}' exhibit a {strength} {rel_type} "
                        f"correlation (r = {best_r:.2f}). Changes in one strongly align with changes in the other."
                    ),
                    "severity": "info",
                }
            )

    # 5. Skewness & outliers pattern
    for col in meaningful_nums[:3]:
        s = df[col].dropna()
        if len(s) >= 10:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
                if outliers > 0:
                    insights.append(
                        {
                            "category": "Distribution & Outliers",
                            "title": f"Outliers Identified in '{col}'",
                            "detail": (
                                f"'{col}' contains {outliers:,} statistical outlier(s) ({outliers / len(s) * 100:.1f}% of values) "
                                f"outside the IQR range [{q1 - 1.5 * iqr:,.2f}, {q3 + 1.5 * iqr:,.2f}]."
                            ),
                            "severity": "info",
                        }
                    )
                    break

    return insights


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a GitHub-flavored Markdown table without extra dependencies."""
    if df.empty:
        return "_No data available._"
    headers = [str(c) for c in df.columns]
    header_row = "| " + " | ".join(headers) + " |"
    sep_row = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_rows = []
    for _, row in df.iterrows():
        cells = [str(val).replace("|", "\\|") for val in row.tolist()]
        body_rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header_row, sep_row, *body_rows])


def generate_business_story_report(
    df: pd.DataFrame,
    metadata: Dict[str, Any],
    insights: List[Dict[str, str]],
    numeric_summary: pd.DataFrame,
    cat_summary: pd.DataFrame,
    corr_pairs: pd.DataFrame,
) -> str:
    """
    Convert dataset statistics and automated insights into a structured Markdown business report.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# Analytics & Data Storytelling Report",
        f"**Source File:** {metadata.get('file_name', 'Uploaded Dataset')}  ",
        f"**Generated:** {timestamp}  ",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        f"- **Total Records:** {len(df):,}",
        f"- **Total Columns:** {df.shape[1]} ({len(metadata.get('numeric_cols', []))} numeric, "
        f"{len(metadata.get('categorical_cols', []))} categorical, {len(metadata.get('datetime_cols', []))} datetime)",
        f"- **Missing Values:** {int(df.isna().sum().sum()):,}",
        f"- **Duplicate Records:** {int(df.duplicated().sum()):,}",
        "",
        "## 2. Key Automated Insights",
    ]

    for idx, item in enumerate(insights, start=1):
        lines.append(f"{idx}. **[{item['category']}] {item['title']}:** {item['detail']}")

    lines.extend(["", "## 3. Statistical Summary (Numerical Columns)"])
    if not numeric_summary.empty:
        lines.append(_df_to_markdown(numeric_summary))
    else:
        lines.append("_No numerical columns present in this dataset._")

    lines.extend(["", "## 4. Categorical Overview"])
    if not cat_summary.empty:
        lines.append(_df_to_markdown(cat_summary))
    else:
        lines.append("_No categorical columns present in this dataset._")

    lines.extend(["", "## 5. Top Variable Relationships"])
    if not corr_pairs.empty:
        lines.append(_df_to_markdown(corr_pairs.head(10)))
    else:
        lines.append("_Fewer than two numerical columns available for correlation analysis._")

    lines.extend(
        [
            "",
            "## 6. Recommended Next Steps",
            "- Address any flagged missing values or duplicate rows using the **Data Cleaning** studio before modeling.",
            "- Investigate high-performing and low-performing segments to uncover operational drivers.",
            "- Monitor strongly correlated metrics and statistical outliers for forecasting or anomaly alerts.",
        ]
    )

    return "\n".join(lines)
