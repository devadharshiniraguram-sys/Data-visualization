"""
visualizations.py
Interactive Plotly chart builders, Matplotlib/Seaborn PNG image exporters,
auto chart recommendation engine, and chart-level plain-English insights.
"""

from __future__ import annotations

import io
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

POWERBI_PALETTE = [
    "#0078D4",  # Power BI Blue
    "#00B7C3",  # Teal
    "#FFB900",  # Amber Gold
    "#E74856",  # Coral Red
    "#8764B8",  # Purple
    "#107C10",  # Emerald Green
    "#FF8C00",  # Orange
    "#0099BC",  # Cyan
    "#744DA9",  # Indigo
    "#4A5459",  # Slate
]

CHART_TYPES = [
    "Bar Chart",
    "Line Chart",
    "Pie Chart",
    "Scatter Plot",
    "Histogram",
    "Box Plot",
    "Heatmap",
    "Area Chart",
]


def recommend_chart(
    df: pd.DataFrame,
    x_col: Optional[str],
    y_col: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Recommend the most suitable chart type based on the selected columns' data types and cardinality.

    Returns:
        (recommended_chart_type, explanation)
    """
    if not x_col or x_col not in df.columns:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) >= 2:
            return "Heatmap", "Multiple numeric columns are available; a correlation Heatmap reveals relationships at a glance."
        return "Bar Chart", "Select a column to get a tailored chart recommendation."

    x_is_num = pd.api.types.is_numeric_dtype(df[x_col])
    x_is_dt = pd.api.types.is_datetime64_any_dtype(df[x_col])
    x_unique = int(df[x_col].nunique(dropna=True))

    y_valid = bool(y_col and y_col != "(None)" and y_col in df.columns)
    y_is_num = pd.api.types.is_numeric_dtype(df[y_col]) if y_valid else False

    if x_is_dt and y_valid and y_is_num:
        return (
            "Line Chart",
            f"'{x_col}' is a date/time field and '{y_col}' is numeric — a Line Chart best highlights trends over time.",
        )

    if not x_is_num and not x_is_dt:
        if not y_valid:
            if x_unique <= 6:
                return (
                    "Pie Chart",
                    f"'{x_col}' has {x_unique} distinct categories — a Pie Chart clearly shows proportional share.",
                )
            return (
                "Bar Chart",
                f"'{x_col}' is categorical with {x_unique} categories — a Bar Chart compares category counts cleanly.",
            )
        if y_is_num:
            if x_unique <= 5:
                return (
                    "Bar Chart",
                    f"Comparing numeric '{y_col}' across {x_unique} '{x_col}' categories works best with a Bar Chart.",
                )
            return (
                "Bar Chart",
                f"'{x_col}' ({x_unique} categories) vs. numeric '{y_col}' is ideal for a sorted Bar Chart.",
            )

    if x_is_num and not y_valid:
        return (
            "Histogram",
            f"'{x_col}' is a single numeric variable — a Histogram reveals its distribution, peaks, and spread.",
        )

    if x_is_num and y_valid and y_is_num:
        if x_col == y_col:
            return (
                "Box Plot",
                f"Inspecting '{x_col}' alone with a Box Plot highlights median, quartiles, and outliers.",
            )
        return (
            "Scatter Plot",
            f"Both '{x_col}' and '{y_col}' are numeric — a Scatter Plot reveals correlation, clusters, and outliers.",
        )

    return "Bar Chart", "A Bar Chart provides a clear, reliable comparison for your selected fields."


def _aggregate_series(
    df: pd.DataFrame,
    x_col: str,
    y_col: Optional[str],
    color_col: Optional[str],
    agg_func: str,
    top_n: int,
) -> pd.DataFrame:
    """Aggregate DataFrame for Bar, Pie, Line, or Area charts when grouping is appropriate."""
    use_color = bool(color_col and color_col != "(None)" and color_col in df.columns and color_col != x_col)
    group_cols = [x_col] + ([color_col] if use_color else [])

    if not y_col or y_col == "(None)" or y_col not in df.columns:
        agg_df = df.groupby(group_cols, dropna=False).size().reset_index(name="Count")
    else:
        func_map = {
            "Sum": "sum",
            "Mean": "mean",
            "Median": "median",
            "Count": "count",
            "Min": "min",
            "Max": "max",
        }
        pd_func = func_map.get(agg_func, "sum")
        if pd_func != "count" and not pd.api.types.is_numeric_dtype(df[y_col]):
            pd_func = "count"
        agg_df = df.groupby(group_cols, dropna=False)[y_col].agg(pd_func).reset_index()

    # Limit high-cardinality categorical X-axes to Top N for readability
    if not pd.api.types.is_datetime64_any_dtype(df[x_col]) and not pd.api.types.is_numeric_dtype(df[x_col]):
        value_col = agg_df.columns[-1]
        top_cats = (
            agg_df.groupby(x_col, dropna=False)[value_col]
            .sum()
            .sort_values(ascending=False)
            .head(top_n)
            .index
        )
        agg_df = agg_df[agg_df[x_col].isin(top_cats)]
    elif pd.api.types.is_datetime64_any_dtype(df[x_col]):
        agg_df = agg_df.sort_values(by=x_col)

    return agg_df


def _apply_plotly_theme(fig: go.Figure, title: str) -> go.Figure:
    """Apply clean Power BI-inspired layout styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=17, color="#1B2A4A", family="Segoe UI, Arial, sans-serif")),
        template="plotly_white",
        colorway=POWERBI_PALETTE,
        font=dict(family="Segoe UI, Arial, sans-serif", size=12, color="#2D3748"),
        margin=dict(l=45, r=25, t=55, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(255,255,255,0.8)",
        ),
        hoverlabel=dict(bgcolor="#1B2A4A", font_size=12, font_color="white"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EEF2F6", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#EEF2F6", zeroline=False)
    return fig


def build_plotly_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    color_col: Optional[str] = None,
    agg_func: str = "Sum",
    top_n: int = 15,
    bins: int = 25,
    show_trendline: bool = True,
) -> Tuple[Optional[go.Figure], Optional[str]]:
    """
    Build an interactive Plotly figure for any of the 8 supported chart types.

    Returns:
        (fig, error_message)
    """
    if df.empty:
        return None, "Filtered dataset has 0 rows. Adjust your filters to display charts."

    color = color_col if (color_col and color_col != "(None)" and color_col in df.columns) else None
    y = y_col if (y_col and y_col != "(None)" and y_col in df.columns) else None

    try:
        if chart_type == "Bar Chart":
            if not x_col or x_col not in df.columns:
                return None, "Please select an X-axis column for the Bar Chart."
            agg_df = _aggregate_series(df, x_col, y, color, agg_func, top_n)
            metric_col = agg_df.columns[-1]
            if not color:
                agg_df = agg_df.sort_values(by=metric_col, ascending=False)
            title = f"{agg_func} of {y} by {x_col}" if y else f"Record Count by {x_col}"
            fig = px.bar(
                agg_df,
                x=x_col,
                y=metric_col,
                color=color,
                barmode="group",
                text_auto=".2s",
                color_discrete_sequence=POWERBI_PALETTE,
            )
            fig.update_traces(textposition="outside", cliponaxis=False)
            return _apply_plotly_theme(fig, title), None

        elif chart_type == "Line Chart":
            if not x_col or x_col not in df.columns:
                return None, "Please select an X-axis column for the Line Chart."
            agg_df = _aggregate_series(df, x_col, y, color, agg_func, top_n=100)
            metric_col = agg_df.columns[-1]
            agg_df = agg_df.sort_values(by=x_col)
            title = f"{agg_func} of {y} over {x_col}" if y else f"Trend of Record Count by {x_col}"
            fig = px.line(
                agg_df,
                x=x_col,
                y=metric_col,
                color=color,
                markers=True,
                color_discrete_sequence=POWERBI_PALETTE,
            )
            return _apply_plotly_theme(fig, title), None

        elif chart_type == "Area Chart":
            if not x_col or x_col not in df.columns:
                return None, "Please select an X-axis column for the Area Chart."
            agg_df = _aggregate_series(df, x_col, y, color, agg_func, top_n=100)
            metric_col = agg_df.columns[-1]
            agg_df = agg_df.sort_values(by=x_col)
            title = f"Cumulative / Area Trend: {metric_col} by {x_col}"
            fig = px.area(
                agg_df,
                x=x_col,
                y=metric_col,
                color=color,
                color_discrete_sequence=POWERBI_PALETTE,
            )
            return _apply_plotly_theme(fig, title), None

        elif chart_type == "Pie Chart":
            if not x_col or x_col not in df.columns:
                return None, "Please select a Category column for the Pie Chart."
            agg_df = _aggregate_series(df, x_col, y, None, agg_func, min(top_n, 12))
            metric_col = agg_df.columns[-1]
            title = f"Share of {metric_col} by {x_col}"
            fig = px.pie(
                agg_df,
                names=x_col,
                values=metric_col,
                hole=0.42,
                color_discrete_sequence=POWERBI_PALETTE,
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
            return _apply_plotly_theme(fig, title), None

        elif chart_type == "Scatter Plot":
            if not x_col or not y or x_col not in df.columns or y not in df.columns:
                return None, "Scatter Plot requires both X-axis and Y-axis columns."
            plot_df = df[[c for c in {x_col, y, color} if c is not None]].dropna(subset=[x_col, y])
            if plot_df.empty:
                return None, "No non-null pairs available for the selected X and Y columns."
            if len(plot_df) > 5000:
                plot_df = plot_df.sample(5000, random_state=42)
            title = f"{y} vs. {x_col}"
            fig = px.scatter(
                plot_df,
                x=x_col,
                y=y,
                color=color,
                opacity=0.78,
                color_discrete_sequence=POWERBI_PALETTE,
            )
            if (
                show_trendline
                and pd.api.types.is_numeric_dtype(plot_df[x_col])
                and pd.api.types.is_numeric_dtype(plot_df[y])
                and len(plot_df) >= 3
            ):
                x_vals = plot_df[x_col].to_numpy(dtype=float)
                y_vals = plot_df[y].to_numpy(dtype=float)
                if np.std(x_vals) > 0:
                    slope, intercept = np.polyfit(x_vals, y_vals, 1)
                    x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
                    y_line = slope * x_line + intercept
                    fig.add_trace(
                        go.Scatter(
                            x=x_line,
                            y=y_line,
                            mode="lines",
                            name="Trendline",
                            line=dict(color="#E74856", width=2.5, dash="dash"),
                        )
                    )
            return _apply_plotly_theme(fig, title), None

        elif chart_type == "Histogram":
            target_col = x_col if (x_col and x_col in df.columns) else y
            if not target_col:
                return None, "Please select a column for the Histogram."
            title = f"Distribution of {target_col}"
            fig = px.histogram(
                df,
                x=target_col,
                color=color,
                nbins=bins,
                marginal="box",
                color_discrete_sequence=POWERBI_PALETTE,
            )
            return _apply_plotly_theme(fig, title), None

        elif chart_type == "Box Plot":
            if not y and not x_col:
                return None, "Please select at least one numeric column for the Box Plot."
            if y and pd.api.types.is_numeric_dtype(df[y]):
                plot_x = x_col if (x_col and x_col != y) else None
                title = f"Box Plot of {y}" + (f" by {plot_x}" if plot_x else "")
                fig = px.box(
                    df,
                    x=plot_x,
                    y=y,
                    color=color or plot_x,
                    points="outliers",
                    color_discrete_sequence=POWERBI_PALETTE,
                )
            elif x_col and pd.api.types.is_numeric_dtype(df[x_col]):
                title = f"Box Plot of {x_col}"
                fig = px.box(
                    df,
                    y=x_col,
                    color=color,
                    points="outliers",
                    color_discrete_sequence=POWERBI_PALETTE,
                )
            else:
                return None, "Box Plot requires at least one numeric column on the X or Y axis."
            return _apply_plotly_theme(fig, title), None

        elif chart_type == "Heatmap":
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(num_cols) < 2:
                return None, "Correlation Heatmap requires at least 2 numeric columns."
            corr = df[num_cols].corr().round(2)
            fig = px.imshow(
                corr,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
            )
            return _apply_plotly_theme(fig, "Correlation Matrix Heatmap"), None

        return None, f"Unsupported chart type: {chart_type}"

    except Exception as exc:
        return None, f"Unable to render {chart_type}: {exc}"


def render_matplotlib_png(
    df: pd.DataFrame,
    chart_type: str,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    color_col: Optional[str] = None,
    agg_func: str = "Sum",
    top_n: int = 15,
    bins: int = 25,
) -> Optional[bytes]:
    """
    Render any of the 8 chart types using Matplotlib/Seaborn and return PNG bytes
    for high-resolution image download.
    """
    if df.empty:
        return None

    color = color_col if (color_col and color_col != "(None)" and color_col in df.columns) else None
    y = y_col if (y_col and y_col != "(None)" and y_col in df.columns) else None

    sns.set_theme(style="whitegrid", palette=POWERBI_PALETTE)
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=180)

    try:
        if chart_type == "Bar Chart" and x_col:
            agg_df = _aggregate_series(df, x_col, y, color, agg_func, top_n)
            metric_col = agg_df.columns[-1]
            if not color:
                agg_df = agg_df.sort_values(by=metric_col, ascending=False)
                sns.barplot(data=agg_df, x=x_col, y=metric_col, ax=ax, color=POWERBI_PALETTE[0])
            else:
                sns.barplot(data=agg_df, x=x_col, y=metric_col, hue=color, ax=ax)
            ax.set_title(f"{agg_func} of {y} by {x_col}" if y else f"Record Count by {x_col}", fontweight="bold")
            plt.xticks(rotation=30, ha="right")

        elif chart_type == "Line Chart" and x_col:
            agg_df = _aggregate_series(df, x_col, y, color, agg_func, top_n=100).sort_values(by=x_col)
            metric_col = agg_df.columns[-1]
            sns.lineplot(data=agg_df, x=x_col, y=metric_col, hue=color, marker="o", ax=ax)
            ax.set_title(f"{metric_col} over {x_col}", fontweight="bold")
            plt.xticks(rotation=30, ha="right")

        elif chart_type == "Area Chart" and x_col:
            agg_df = _aggregate_series(df, x_col, y, None, agg_func, top_n=100).sort_values(by=x_col)
            metric_col = agg_df.columns[-1]
            x_vals = range(len(agg_df)) if not pd.api.types.is_numeric_dtype(agg_df[x_col]) else agg_df[x_col]
            ax.fill_between(x_vals, agg_df[metric_col], color=POWERBI_PALETTE[0], alpha=0.35)
            ax.plot(x_vals, agg_df[metric_col], color=POWERBI_PALETTE[0], linewidth=2)
            if not pd.api.types.is_numeric_dtype(agg_df[x_col]):
                step = max(1, len(agg_df) // 10)
                ax.set_xticks(list(x_vals)[::step])
                ax.set_xticklabels(agg_df[x_col].astype(str).iloc[::step], rotation=30, ha="right")
            ax.set_title(f"Area Chart: {metric_col} by {x_col}", fontweight="bold")
            ax.set_ylabel(metric_col)

        elif chart_type == "Pie Chart" and x_col:
            agg_df = _aggregate_series(df, x_col, y, None, agg_func, min(top_n, 10))
            metric_col = agg_df.columns[-1]
            ax.pie(
                agg_df[metric_col].abs(),
                labels=agg_df[x_col].astype(str),
                autopct="%1.1f%%",
                startangle=140,
                colors=POWERBI_PALETTE,
                wedgeprops=dict(width=0.58, edgecolor="white"),
            )
            ax.set_title(f"Share of {metric_col} by {x_col}", fontweight="bold")

        elif chart_type == "Scatter Plot" and x_col and y:
            plot_df = df[[c for c in {x_col, y, color} if c is not None]].dropna(subset=[x_col, y])
            if len(plot_df) > 3000:
                plot_df = plot_df.sample(3000, random_state=42)
            sns.scatterplot(data=plot_df, x=x_col, y=y, hue=color, alpha=0.75, ax=ax)
            ax.set_title(f"{y} vs. {x_col}", fontweight="bold")

        elif chart_type == "Histogram" and (x_col or y):
            target = x_col if x_col else y
            sns.histplot(data=df, x=target, hue=color, bins=bins, kde=True, ax=ax)
            ax.set_title(f"Distribution of {target}", fontweight="bold")

        elif chart_type == "Box Plot" and (x_col or y):
            if y and pd.api.types.is_numeric_dtype(df[y]):
                plot_x = x_col if (x_col and x_col != y) else None
                sns.boxplot(data=df, x=plot_x, y=y, ax=ax)
                ax.set_title(f"Box Plot of {y}", fontweight="bold")
                if plot_x:
                    plt.xticks(rotation=30, ha="right")
            elif x_col and pd.api.types.is_numeric_dtype(df[x_col]):
                sns.boxplot(data=df, y=x_col, ax=ax)
                ax.set_title(f"Box Plot of {x_col}", fontweight="bold")
            else:
                plt.close(fig)
                return None

        elif chart_type == "Heatmap":
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(num_cols) < 2:
                plt.close(fig)
                return None
            corr = df[num_cols].corr()
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
            ax.set_title("Correlation Matrix Heatmap", fontweight="bold")

        else:
            plt.close(fig)
            return None

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf.getvalue()

    except Exception:
        plt.close(fig)
        return None


def explain_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    agg_func: str = "Sum",
) -> str:
    """
    Generate a plain-English AI-style explanation of what the rendered chart reveals.
    """
    if df.empty:
        return "No rows match the current filter selection, so no pattern can be summarized."

    y = y_col if (y_col and y_col != "(None)" and y_col in df.columns) else None

    if chart_type == "Heatmap":
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) < 2:
            return "At least two numerical columns are needed to evaluate correlation strength."
        corr = df[num_cols].corr()
        best_pair = None
        best_val = 0.0
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                v = corr.iloc[i, j]
                if pd.notna(v) and abs(v) > abs(best_val):
                    best_val = float(v)
                    best_pair = (num_cols[i], num_cols[j])
        if best_pair:
            direction = "positively" if best_val > 0 else "negatively"
            strength = "strongly" if abs(best_val) >= 0.7 else "moderately" if abs(best_val) >= 0.4 else "weakly"
            return (
                f"The strongest relationship in this heatmap is between **{best_pair[0]}** and **{best_pair[1]}**, "
                f"which are {strength} {direction} correlated (**r = {best_val:.2f}**)."
            )
        return "No significant pairwise numeric correlations were detected."

    if chart_type in ("Bar Chart", "Pie Chart") and x_col and x_col in df.columns:
        agg_df = _aggregate_series(df, x_col, y, None, agg_func, top_n=50)
        metric_col = agg_df.columns[-1]
        agg_df = agg_df.sort_values(by=metric_col, ascending=False).reset_index(drop=True)
        if len(agg_df) >= 2:
            top_name, top_val = agg_df.iloc[0][x_col], agg_df.iloc[0][metric_col]
            bot_name, bot_val = agg_df.iloc[-1][x_col], agg_df.iloc[-1][metric_col]
            total = agg_df[metric_col].sum()
            top_share = (top_val / total * 100.0) if total else 0.0
            return (
                f"**{top_name}** leads all `{x_col}` groups with **{top_val:,.2f}** ({top_share:.1f}% of total), "
                f"whereas **{bot_name}** is the lowest among displayed groups at **{bot_val:,.2f}**."
            )
        return f"Only one `{x_col}` group is present in the filtered view."

    if chart_type in ("Line Chart", "Area Chart") and x_col and x_col in df.columns:
        agg_df = _aggregate_series(df, x_col, y, None, agg_func, top_n=200).sort_values(by=x_col)
        metric_col = agg_df.columns[-1]
        vals = agg_df[metric_col].dropna()
        if len(vals) >= 2:
            first_v, last_v = float(vals.iloc[0]), float(vals.iloc[-1])
            pct_change = ((last_v - first_v) / abs(first_v) * 100.0) if first_v != 0 else 0.0
            direction = "upward" if last_v > first_v else "downward" if last_v < first_v else "flat"
            peak_idx = agg_df[metric_col].idxmax()
            peak_x = agg_df.loc[peak_idx, x_col]
            peak_y = agg_df.loc[peak_idx, metric_col]
            return (
                f"Across `{x_col}`, **{metric_col}** shows an overall **{direction}** movement "
                f"({pct_change:+.1f}% from start to end), peaking at **{peak_y:,.2f}** on `{peak_x}`."
            )

    if chart_type == "Scatter Plot" and x_col and y and x_col in df.columns:
        pair_df = df[[x_col, y]].dropna()
        if (
            len(pair_df) >= 3
            and pd.api.types.is_numeric_dtype(pair_df[x_col])
            and pd.api.types.is_numeric_dtype(pair_df[y])
        ):
            r = float(pair_df[x_col].corr(pair_df[y]))
            if pd.notna(r):
                strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
                direction = "positive (both rise together)" if r > 0 else "negative (one falls as the other rises)"
                return f"`{x_col}` and `{y}` show a **{strength} {direction}** relationship (**r = {r:.2f}** across {len(pair_df):,} points)."

    if chart_type in ("Histogram", "Box Plot"):
        target = y if (y and pd.api.types.is_numeric_dtype(df[y])) else x_col
        if target and target in df.columns and pd.api.types.is_numeric_dtype(df[target]):
            s = df[target].dropna()
            if not s.empty:
                q1, med, q3 = s.quantile(0.25), s.median(), s.quantile(0.75)
                iqr = q3 - q1
                outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
                skew = float(s.skew()) if len(s) > 2 else 0.0
                skew_desc = "right-skewed (high tail)" if skew > 0.75 else "left-skewed (low tail)" if skew < -0.75 else "roughly symmetric"
                return (
                    f"`{target}` has a median of **{med:,.2f}** (middle 50% spans **{q1:,.2f}** to **{q3:,.2f}**), "
                    f"is **{skew_desc}**, and contains **{outliers:,}** statistical outlier(s)."
                )

    return "Adjust the selected columns or aggregation to inspect specific patterns in this view."
