"""
app.py
Interactive Data Visualization & Analytics Dashboard (Power BI-inspired Streamlit UI).
"""

from __future__ import annotations

import io
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from data_analysis import (
    classify_columns,
    compute_categorical_summary,
    compute_correlation_analysis,
    compute_numeric_summary,
    filter_dataframe,
)
from data_cleaning import clean_dataset, get_duplicate_summary, get_missing_summary
from data_loader import get_dataset_metadata, get_excel_sheet_names, load_dataset
from insights import generate_automated_insights, generate_business_story_report
from visualizations import (
    CHART_TYPES,
    build_plotly_chart,
    explain_chart,
    recommend_chart,
    render_matplotlib_png,
)

st.set_page_config(
    page_title="InsightBI — Interactive Data Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply Power BI-inspired card styling, spacing, and typography."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }
        [data-testid="stSidebar"] {
            background-color: #132238;
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] .stRadio > div {
            gap: 0.25rem;
        }
        [data-testid="stSidebar"] .stSelectbox label,
        [data-testid="stSidebar"] .stFileUploader label {
            color: #CBD5E1 !important;
            font-weight: 600;
        }
        [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
            background-color: #1E3250;
            border: 1px dashed #3B82F6;
        }
        [data-testid="stSidebar"] [data-testid="stFileUploader"] button {
            background-color: #0078D4;
            color: white;
            border: none;
        }
        .kpi-card {
            background: #FFFFFF;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            border-left: 5px solid #0078D4;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
            margin-bottom: 0.75rem;
        }
        .kpi-card.teal { border-left-color: #00B7C3; }
        .kpi-card.amber { border-left-color: #FFB900; }
        .kpi-card.coral { border-left-color: #E74856; }
        .kpi-card.green { border-left-color: #107C10; }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.25rem;
        }
        .section-banner {
            background: linear-gradient(135deg, #0078D4 0%, #005A9E 100%);
            color: #FFFFFF;
            padding: 1.15rem 1.5rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 12px rgba(0, 120, 212, 0.18);
        }
        .section-banner h2 {
            margin: 0;
            font-size: 1.45rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .section-banner p {
            margin: 0.25rem 0 0 0;
            font-size: 0.92rem;
            color: #E0F2FE;
        }
        .insight-card {
            background: #FFFFFF;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0078D4;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
        .insight-card.positive { border-left-color: #107C10; }
        .insight-card.warning { border-left-color: #E74856; }
        .insight-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #0078D4;
            margin-bottom: 0.25rem;
        }
        .insight-card.positive .insight-badge { color: #107C10; }
        .insight-card.warning .insight-badge { color: #E74856; }
        .ai-explain-box {
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 4px solid #0078D4;
            border-radius: 8px;
            padding: 0.85rem 1.1rem;
            margin-top: 0.5rem;
            margin-bottom: 0.75rem;
            color: #1E3A8A;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize required session state keys safely."""
    defaults = {
        "raw_df": None,
        "cleaned_df": None,
        "use_cleaned": True,
        "file_name": None,
        "file_size_bytes": 0,
        "file_signature": None,
        "cleaning_log": [],
        "selected_nav": "Dashboard",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_kpi_card(label: str, value: str, sub: str = "", accent: str = "") -> None:
    """Render a Power BI-style metric card."""
    st.markdown(
        f"""
        <div class="kpi-card {accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_banner(title: str, subtitle: str) -> None:
    """Render a clean header banner for the active page."""
    st.markdown(
        f"""
        <div class="section-banner">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def handle_file_upload(uploaded_file, sheet_name: str | None = None) -> None:
    """Load an uploaded CSV/Excel file into session state if new or sheet changed."""
    if uploaded_file is None:
        return

    file_bytes = uploaded_file.getvalue()
    sig = f"{uploaded_file.name}:{len(file_bytes)}:{sheet_name or ''}"
    if st.session_state["file_signature"] == sig and st.session_state["raw_df"] is not None:
        return

    df, err = load_dataset(file_bytes, uploaded_file.name, sheet_name=sheet_name)
    if err:
        st.error(err)
        return

    st.session_state["raw_df"] = df
    st.session_state["cleaned_df"] = df.copy()
    st.session_state["use_cleaned"] = True
    st.session_state["file_name"] = uploaded_file.name
    st.session_state["file_size_bytes"] = len(file_bytes)
    st.session_state["file_signature"] = sig
    st.session_state["cleaning_log"] = []


def get_active_df() -> pd.DataFrame | None:
    """Return the active DataFrame (cleaned or raw) based on user toggle."""
    if st.session_state["raw_df"] is None:
        return None
    if st.session_state["use_cleaned"] and st.session_state["cleaned_df"] is not None:
        return st.session_state["cleaned_df"]
    return st.session_state["raw_df"]


def render_empty_state() -> None:
    """Display friendly onboarding guidance when no dataset has been uploaded yet."""
    render_banner(
        "InsightBI — Interactive Data Visualization & Analytics Dashboard",
        "Transform any CSV or Excel dataset into interactive Power BI-style charts, statistics, and business insights.",
    )
    st.info(
        "Upload a **CSV** or **Excel (.xlsx / .xls)** dataset using the **Quick Upload** panel in the sidebar "
        "or the uploader below to unlock the dashboard."
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("1. Upload Data", "CSV / Excel", "Automatic schema & date detection")
    with col2:
        render_kpi_card("2. Clean Data", "1-Click Fix", "Missing values & duplicate removal", "teal")
    with col3:
        render_kpi_card("3. Visualize", "8+ Charts", "Interactive Plotly + PNG export", "amber")
    with col4:
        render_kpi_card("4. AI Insights", "Auto Report", "Plain-English storytelling & export", "green")


def render_dashboard_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render interactive data filters in an expander and return the filtered DataFrame."""
    col_types = classify_columns(df)
    cat_filters: Dict[str, List[str]] = {}
    num_filters: Dict[str, Tuple[float, float]] = {}
    date_filters: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]] = {}

    filterable_cats = [c for c in col_types["categorical"] if 2 <= df[c].nunique(dropna=True) <= 40]
    filterable_nums = [c for c in col_types["numeric"] if df[c].dropna().nunique() > 1]
    filterable_dates = col_types["datetime"]

    with st.expander("Interactive Data Filters (Slice & Dice Dashboard)", expanded=False):
        if not (filterable_cats or filterable_nums or filterable_dates):
            st.caption("No filterable categorical, numeric range, or date columns detected.")
            return df

        f_col1, f_col2, f_col3 = st.columns(3)

        with f_col1:
            st.markdown("**Categorical Filters**")
            for col in filterable_cats[:3]:
                options = sorted(df[col].dropna().astype(str).unique().tolist())
                selected = st.multiselect(f"{col}", options=options, default=[], key=f"flt_cat_{col}")
                if selected:
                    cat_filters[col] = selected

        with f_col2:
            st.markdown("**Numeric Range Filters**")
            for col in filterable_nums[:3]:
                col_min = float(df[col].min())
                col_max = float(df[col].max())
                if col_min < col_max:
                    chosen = st.slider(
                        f"{col}",
                        min_value=col_min,
                        max_value=col_max,
                        value=(col_min, col_max),
                        key=f"flt_num_{col}",
                    )
                    if chosen != (col_min, col_max):
                        num_filters[col] = chosen

        with f_col3:
            st.markdown("**Date Range Filters**")
            for col in filterable_dates[:2]:
                valid_dates = df[col].dropna()
                if not valid_dates.empty:
                    min_d = valid_dates.min().date()
                    max_d = valid_dates.max().date()
                    if min_d < max_d:
                        chosen_dates = st.date_input(
                            f"{col}",
                            value=(min_d, max_d),
                            min_value=min_d,
                            max_value=max_d,
                            key=f"flt_dt_{col}",
                        )
                        if isinstance(chosen_dates, tuple) and len(chosen_dates) == 2:
                            date_filters[col] = (
                                pd.Timestamp(chosen_dates[0]),
                                pd.Timestamp(chosen_dates[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1),
                            )

    return filter_dataframe(df, cat_filters, num_filters, date_filters)


# ---------------------------------------------------------------------------
# Page Views
# ---------------------------------------------------------------------------

def page_upload_data() -> None:
    render_banner(
        "Upload Data",
        "Import your CSV or Excel file to inspect its structure, size, columns, and data types.",
    )

    uploaded = st.file_uploader(
        "Choose a CSV or Excel dataset",
        type=["csv", "xlsx", "xls"],
        key="main_page_uploader",
    )

    if uploaded is not None:
        sheet = None
        if uploaded.name.lower().endswith((".xlsx", ".xls")):
            try:
                sheets = get_excel_sheet_names(uploaded.getvalue(), uploaded.name)
                if len(sheets) > 1:
                    sheet = st.selectbox("Select Excel Sheet", sheets, key="main_sheet_select")
                elif sheets:
                    sheet = sheets[0]
            except Exception as exc:
                st.error(f"Could not inspect Excel sheets: {exc}")
        handle_file_upload(uploaded, sheet_name=sheet)

    df = get_active_df()
    if df is None:
        st.info("No dataset loaded yet. Drop a `.csv`, `.xlsx`, or `.xls` file above to begin.")
        return

    meta = get_dataset_metadata(df, st.session_state["file_name"], st.session_state["file_size_bytes"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("File Size", meta["file_size"], f"In memory: {meta['memory_mb']:.2f} MB")
    with c2:
        render_kpi_card("Total Rows", f"{meta['rows']:,}", "Active records", "teal")
    with c3:
        render_kpi_card("Total Columns", f"{meta['columns']}", f"{len(meta['numeric_cols'])} numeric · {len(meta['categorical_cols'])} categorical", "amber")
    with c4:
        render_kpi_card("Missing / Duplicates", f"{meta['missing_total']:,} / {meta['duplicate_total']:,}", f"{meta['missing_pct']:.2f}% cells missing", "coral")

    st.subheader("Column Schema & Data Types")
    st.dataframe(meta["schema_df"], use_container_width=True, hide_index=True)

    st.subheader("Dataset Preview")
    preview_rows = st.slider("Rows to preview", min_value=5, max_value=min(200, max(5, len(df))), value=min(20, len(df)))
    st.dataframe(df.head(preview_rows), use_container_width=True)


def page_dashboard() -> None:
    df = get_active_df()
    if df is None:
        render_empty_state()
        return

    render_banner(
        "Executive Analytics Dashboard",
        f"Live overview of {st.session_state['file_name']} ({'Cleaned' if st.session_state['use_cleaned'] else 'Raw'} View)",
    )

    filtered_df = render_dashboard_filters(df)
    col_types = classify_columns(filtered_df)
    num_cols = col_types["numeric"]
    cat_cols = col_types["categorical"]
    dt_cols = col_types["datetime"]

    # KPI Row
    missing_total = int(filtered_df.isna().sum().sum())
    dup_total = int(filtered_df.duplicated().sum())
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Records", f"{len(filtered_df):,}", f"of {len(df):,} total rows")
    with k2:
        render_kpi_card("Total Columns", f"{filtered_df.shape[1]}", f"{len(num_cols)} numeric · {len(cat_cols)} categorical", "teal")
    with k3:
        render_kpi_card("Missing Values", f"{missing_total:,}", "Cells with null values", "amber" if missing_total > 0 else "green")
    with k4:
        render_kpi_card("Duplicate Records", f"{dup_total:,}", "Exact repeated rows", "coral" if dup_total > 0 else "green")

    # Key Statistical Highlights
    if num_cols:
        st.subheader("Key Statistical Information")
        num_summary = compute_numeric_summary(filtered_df, num_cols)
        st.dataframe(
            num_summary[["Column", "Mean", "Median", "Mode", "Min", "Max", "Std Dev"]],
            use_container_width=True,
            hide_index=True,
        )

    # Multi-Chart Overview Grid
    st.subheader("Interactive Dashboard Visuals")
    meaningful_cats = [c for c in cat_cols if 2 <= filtered_df[c].nunique(dropna=True) <= 30]
    primary_num = num_cols[0] if num_cols else None
    primary_cat = meaningful_cats[0] if meaningful_cats else (cat_cols[0] if cat_cols else None)

    row1_left, row1_right = st.columns(2)

    with row1_left:
        if primary_cat:
            fig1, err1 = build_plotly_chart(
                filtered_df,
                "Bar Chart",
                x_col=primary_cat,
                y_col=primary_num,
                agg_func="Sum" if primary_num else "Count",
                top_n=10,
            )
            if fig1:
                st.plotly_chart(fig1, use_container_width=True)
            elif err1:
                st.warning(err1)
        elif primary_num:
            fig1, _ = build_plotly_chart(filtered_df, "Histogram", x_col=primary_num)
            if fig1:
                st.plotly_chart(fig1, use_container_width=True)

    with row1_right:
        if dt_cols and primary_num:
            fig2, _ = build_plotly_chart(
                filtered_df, "Line Chart", x_col=dt_cols[0], y_col=primary_num, agg_func="Sum"
            )
            if fig2:
                st.plotly_chart(fig2, use_container_width=True)
        elif primary_cat:
            fig2, _ = build_plotly_chart(
                filtered_df,
                "Pie Chart",
                x_col=primary_cat,
                y_col=primary_num,
                agg_func="Sum" if primary_num else "Count",
                top_n=8,
            )
            if fig2:
                st.plotly_chart(fig2, use_container_width=True)
        elif len(num_cols) >= 2:
            fig2, _ = build_plotly_chart(
                filtered_df, "Scatter Plot", x_col=num_cols[0], y_col=num_cols[1]
            )
            if fig2:
                st.plotly_chart(fig2, use_container_width=True)

    row2_left, row2_right = st.columns(2)
    with row2_left:
        if primary_num:
            fig3, _ = build_plotly_chart(filtered_df, "Histogram", x_col=primary_num, bins=25)
            if fig3:
                st.plotly_chart(fig3, use_container_width=True)
        elif len(cat_cols) >= 2:
            fig3, _ = build_plotly_chart(filtered_df, "Bar Chart", x_col=cat_cols[1], top_n=10)
            if fig3:
                st.plotly_chart(fig3, use_container_width=True)

    with row2_right:
        if len(num_cols) >= 2:
            fig4, _ = build_plotly_chart(filtered_df, "Heatmap")
            if fig4:
                st.plotly_chart(fig4, use_container_width=True)
        elif primary_num:
            fig4, _ = build_plotly_chart(filtered_df, "Box Plot", x_col=primary_cat, y_col=primary_num)
            if fig4:
                st.plotly_chart(fig4, use_container_width=True)

    # Quick Top Insights Preview
    st.subheader("Automated Highlights")
    top_insights = generate_automated_insights(filtered_df)[:3]
    i_cols = st.columns(len(top_insights)) if top_insights else []
    for idx, item in enumerate(top_insights):
        with i_cols[idx]:
            sev = item.get("severity", "info")
            st.markdown(
                f"""
                <div class="insight-card {sev}">
                    <div class="insight-badge">{item['category']}</div>
                    <div><strong>{item['title']}</strong></div>
                    <div style="font-size:0.88rem;color:#475569;margin-top:0.25rem;">{item['detail']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def page_data_cleaning() -> None:
    if st.session_state["raw_df"] is None:
        render_empty_state()
        return

    render_banner(
        "Data Cleaning Studio",
        "Detect missing values and duplicate rows, apply cleaning rules, and compare before vs. after.",
    )

    raw_df = st.session_state["raw_df"]
    active_df = st.session_state["cleaned_df"] if st.session_state["cleaned_df"] is not None else raw_df

    miss_summary = get_missing_summary(active_df)
    dup_summary = get_duplicate_summary(active_df)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Current Rows", f"{len(active_df):,}", f"Raw had {len(raw_df):,} rows")
    with c2:
        render_kpi_card("Current Columns", f"{active_df.shape[1]}", f"Raw had {raw_df.shape[1]} cols", "teal")
    with c3:
        total_miss = int(active_df.isna().sum().sum())
        render_kpi_card("Missing Cells", f"{total_miss:,}", "Across all columns", "amber" if total_miss > 0 else "green")
    with c4:
        render_kpi_card(
            "Duplicate Rows",
            f"{dup_summary['duplicate_count']:,}",
            f"{dup_summary['duplicate_pct']}% of current dataset",
            "coral" if dup_summary["duplicate_count"] > 0 else "green",
        )

    tab_inspect, tab_clean = st.tabs(["Missing & Duplicate Diagnostics", "Apply Cleaning Pipeline"])

    with tab_inspect:
        col_left, col_right = st.columns([1.15, 1])
        with col_left:
            st.markdown("#### Missing Values Breakdown")
            st.dataframe(miss_summary, use_container_width=True, hide_index=True)
        with col_right:
            st.markdown("#### Duplicate Records Preview")
            if dup_summary["duplicate_count"] > 0:
                st.warning(f"Found {dup_summary['duplicate_count']:,} duplicate row(s). Showing repeated records below:")
                st.dataframe(dup_summary["duplicate_rows_preview"], use_container_width=True)
            else:
                st.success("Zero duplicate rows detected in the active dataset.")

    with tab_clean:
        st.markdown("Configure cleaning options below and click **Apply Cleaning** to update the active dataset.")

        with st.form("cleaning_form"):
            fc1, fc2 = st.columns(2)
            with fc1:
                missing_strategy = st.selectbox(
                    "Missing Values Strategy",
                    [
                        "Keep as is",
                        "Fill numeric with Mean, categorical with Mode",
                        "Fill numeric with Median, categorical with Mode",
                        "Drop rows with any missing values",
                        "Drop columns above missing % threshold",
                        "Fill all with Custom Value",
                        "Forward Fill (ffill)",
                        "Backward Fill (bfill)",
                    ],
                )
                threshold_pct = st.slider(
                    "Drop columns missing more than (%)",
                    min_value=10,
                    max_value=95,
                    value=50,
                    help="Used when 'Drop columns above missing % threshold' is selected.",
                )
                custom_text = st.text_input("Custom fill value (for text/categorical)", value="Unknown")
                custom_num = st.number_input("Custom fill value (for numeric)", value=0.0)

            with fc2:
                drop_dups = st.checkbox("Remove exact duplicate records", value=True)
                trim_ws = st.checkbox("Trim extra whitespace in text columns", value=True)
                std_cols = st.checkbox("Standardize column names (snake_case)", value=False)
                cols_to_drop = st.multiselect(
                    "Drop specific columns (optional)",
                    options=raw_df.columns.tolist(),
                )
                source_choice = st.radio(
                    "Apply rules on top of:",
                    ["Original Raw Dataset", "Current Cleaned Dataset"],
                    horizontal=True,
                )

            submitted = st.form_submit_button("Apply Cleaning", type="primary")

        btn_col1, btn_col2 = st.columns([1, 4])
        with btn_col1:
            if st.button("Reset to Raw Dataset"):
                st.session_state["cleaned_df"] = raw_df.copy()
                st.session_state["cleaning_log"] = ["Reset dataset back to original uploaded file."]
                st.session_state["use_cleaned"] = True
                st.rerun()

        if submitted:
            base_df = raw_df if source_choice == "Original Raw Dataset" else active_df
            cleaned, log = clean_dataset(
                base_df,
                drop_columns=cols_to_drop,
                trim_whitespace=trim_ws,
                standardize_column_names=std_cols,
                drop_duplicates=drop_dups,
                missing_strategy=missing_strategy,
                missing_drop_threshold_pct=float(threshold_pct),
                custom_fill_value=custom_text,
                numeric_fill_custom=float(custom_num),
            )
            st.session_state["cleaned_df"] = cleaned
            st.session_state["cleaning_log"] = log
            st.session_state["use_cleaned"] = True
            st.success("Cleaning pipeline applied successfully!")
            st.rerun()

        if st.session_state["cleaning_log"]:
            st.markdown("#### Cleaning Audit Log")
            for entry in st.session_state["cleaning_log"]:
                st.write(f"- {entry}")

    st.subheader("Cleaned Dataset Preview")
    st.dataframe(active_df.head(50), use_container_width=True)


def page_data_analysis() -> None:
    df = get_active_df()
    if df is None:
        render_empty_state()
        return

    render_banner(
        "Exploratory Data Analysis (EDA)",
        "Inspect numerical statistics (mean, median, mode, min, max), categorical distributions, and correlations.",
    )

    col_types = classify_columns(df)
    num_cols = col_types["numeric"]
    cat_cols = col_types["categorical"]
    dt_cols = col_types["datetime"]

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Numerical Columns", str(len(num_cols)), ", ".join(num_cols[:4]) or "None")
    with c2:
        render_kpi_card("Categorical / Text Columns", str(len(cat_cols)), ", ".join(cat_cols[:4]) or "None", "teal")
    with c3:
        render_kpi_card("Datetime Columns", str(len(dt_cols)), ", ".join(dt_cols[:4]) or "None", "amber")

    tab_num, tab_cat, tab_corr = st.tabs(
        ["Numerical Statistics", "Categorical Summary", "Correlation Matrix"]
    )

    with tab_num:
        if not num_cols:
            st.info("No numerical columns found in this dataset.")
        else:
            num_summary = compute_numeric_summary(df, num_cols)
            st.dataframe(num_summary, use_container_width=True, hide_index=True)

            selected_num = st.selectbox("Inspect single column distribution", num_cols, key="eda_num_col")
            s = df[selected_num].dropna()
            if not s.empty:
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Mean", f"{s.mean():,.3f}")
                m2.metric("Median", f"{s.median():,.3f}")
                modes = s.mode()
                m3.metric("Mode", f"{modes.iloc[0]:,.3f}" if not modes.empty else "N/A")
                m4.metric("Min", f"{s.min():,.3f}")
                m5.metric("Max", f"{s.max():,.3f}")

                fig_hist, _ = build_plotly_chart(df, "Histogram", x_col=selected_num, bins=30)
                if fig_hist:
                    st.plotly_chart(fig_hist, use_container_width=True)

    with tab_cat:
        if not cat_cols:
            st.info("No categorical columns found in this dataset.")
        else:
            cat_summary = compute_categorical_summary(df, cat_cols)
            st.dataframe(cat_summary, use_container_width=True, hide_index=True)

            selected_cat = st.selectbox("Inspect category frequency breakdown", cat_cols, key="eda_cat_col")
            freq_df = (
                df[selected_cat]
                .fillna("Missing")
                .astype(str)
                .value_counts()
                .reset_index()
            )
            freq_df.columns = [selected_cat, "Count"]
            freq_df["Share (%)"] = (freq_df["Count"] / len(df) * 100.0).round(2)

            cl, cr = st.columns([1, 1.4])
            with cl:
                st.dataframe(freq_df.head(25), use_container_width=True, hide_index=True)
            with cr:
                fig_bar, _ = build_plotly_chart(df, "Bar Chart", x_col=selected_cat, top_n=12)
                if fig_bar:
                    st.plotly_chart(fig_bar, use_container_width=True)

    with tab_corr:
        if len(num_cols) < 2:
            st.info("Correlation analysis requires at least 2 numerical columns.")
        else:
            corr_method = st.radio(
                "Correlation Method",
                ["pearson", "spearman", "kendall"],
                horizontal=True,
            )
            corr_matrix, pairs_df = compute_correlation_analysis(df, num_cols, method=corr_method)
            fig_heat, _ = build_plotly_chart(df, "Heatmap")
            if fig_heat:
                st.plotly_chart(fig_heat, use_container_width=True)

            st.markdown("#### Ranked Variable Relationships")
            st.dataframe(pairs_df, use_container_width=True, hide_index=True)


def page_visualizations() -> None:
    df = get_active_df()
    if df is None:
        render_empty_state()
        return

    render_banner(
        "Interactive Visualization Studio",
        "Build 8 chart types dynamically, get Auto Chart Recommendations, AI explanations, and export PNG/HTML.",
    )

    all_cols = df.columns.tolist()
    col_types = classify_columns(df)

    # Controls Panel
    ctrl_left, ctrl_right = st.columns([1, 2.3])

    with ctrl_left:
        st.markdown("#### Chart Builder Controls")

        default_x = (
            col_types["datetime"][0]
            if col_types["datetime"]
            else (col_types["categorical"][0] if col_types["categorical"] else all_cols[0])
        )
        default_y = col_types["numeric"][0] if col_types["numeric"] else "(None)"

        x_col = st.selectbox(
            "X-Axis / Category / Feature",
            options=all_cols,
            index=all_cols.index(default_x),
            key="viz_x",
        )
        y_options = ["(None)"] + all_cols
        y_col = st.selectbox(
            "Y-Axis / Value (optional for counts)",
            options=y_options,
            index=y_options.index(default_y) if default_y in y_options else 0,
            key="viz_y",
        )

        # Auto Chart Recommendation
        rec_chart, rec_reason = recommend_chart(df, x_col, y_col)
        st.info(f"**Auto Chart Recommendation:** `{rec_chart}`\n\n{rec_reason}")

        if "viz_chart_type" not in st.session_state:
            st.session_state["viz_chart_type"] = rec_chart

        if st.button(f"Use Recommended ({rec_chart})", use_container_width=True):
            st.session_state["viz_chart_type"] = rec_chart

        chart_type = st.selectbox(
            "Chart Type (8 Supported)",
            options=CHART_TYPES,
            key="viz_chart_type",
        )

        color_options = ["(None)"] + [c for c in all_cols if df[c].nunique(dropna=True) <= 20]
        color_col = st.selectbox("Color / Group By (optional)", options=color_options, key="viz_color")

        agg_func = "Sum"
        top_n = 15
        bins = 25
        show_trend = True

        if chart_type in ("Bar Chart", "Line Chart", "Area Chart", "Pie Chart"):
            agg_func = st.selectbox("Aggregation", ["Sum", "Mean", "Median", "Count", "Min", "Max"], key="viz_agg")
            top_n = st.slider("Max Categories (Top N)", 5, 30, 15, key="viz_topn")
        elif chart_type == "Histogram":
            bins = st.slider("Number of Bins", 5, 80, 25, key="viz_bins")
        elif chart_type == "Scatter Plot":
            show_trend = st.checkbox("Show Regression Trendline", value=True, key="viz_trend")

    with ctrl_right:
        fig, err = build_plotly_chart(
            df,
            chart_type=chart_type,
            x_col=x_col,
            y_col=y_col,
            color_col=color_col,
            agg_func=agg_func,
            top_n=top_n,
            bins=bins,
            show_trendline=show_trend,
        )

        if err:
            st.warning(err)
        elif fig is not None:
            st.plotly_chart(fig, use_container_width=True)

            # AI-Powered Chart Explanation
            narrative = explain_chart(df, chart_type, x_col=x_col, y_col=y_col, agg_func=agg_func)
            st.markdown(
                f"""
                <div class="ai-explain-box">
                    <strong>AI Chart Explanation:</strong> {narrative}
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Export Buttons (PNG + Interactive HTML)
            dl1, dl2 = st.columns(2)
            with dl1:
                png_bytes = render_matplotlib_png(
                    df,
                    chart_type=chart_type,
                    x_col=x_col,
                    y_col=y_col,
                    color_col=color_col,
                    agg_func=agg_func,
                    top_n=top_n,
                    bins=bins,
                )
                if png_bytes:
                    st.download_button(
                        label="Download Chart as PNG Image",
                        data=png_bytes,
                        file_name=f"{chart_type.lower().replace(' ', '_')}.png",
                        mime="image/png",
                        use_container_width=True,
                    )
            with dl2:
                html_str = fig.to_html(include_plotlyjs="cdn")
                st.download_button(
                    label="Download Interactive Chart (HTML)",
                    data=html_str.encode("utf-8"),
                    file_name=f"{chart_type.lower().replace(' ', '_')}.html",
                    mime="text/html",
                    use_container_width=True,
                )


def page_insights() -> None:
    df = get_active_df()
    if df is None:
        render_empty_state()
        return

    render_banner(
        "Automated Insights & AI Data Storytelling",
        "Plain-English discoveries covering top/bottom categories, time trends, relationships, and anomalies.",
    )

    insights = generate_automated_insights(df)

    st.subheader("Key Patterns Detected")
    for item in insights:
        sev = item.get("severity", "info")
        st.markdown(
            f"""
            <div class="insight-card {sev}">
                <div class="insight-badge">{item['category']}</div>
                <div style="font-size:1.05rem;font-weight:700;color:#0F172A;">{item['title']}</div>
                <div style="font-size:0.94rem;color:#334155;margin-top:0.3rem;">{item['detail']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_types = classify_columns(df)
    num_summary = compute_numeric_summary(df, col_types["numeric"])
    cat_summary = compute_categorical_summary(df, col_types["categorical"])
    _, corr_pairs = compute_correlation_analysis(df, col_types["numeric"])
    meta = get_dataset_metadata(df, st.session_state["file_name"], st.session_state["file_size_bytes"])

    story_md = generate_business_story_report(df, meta, insights, num_summary, cat_summary, corr_pairs)
    st.subheader("AI Business Storytelling Summary")
    st.markdown(story_md)


def page_reports() -> None:
    df = get_active_df()
    if df is None:
        render_empty_state()
        return

    render_banner(
        "Reports & Export Center",
        "Download cleaned datasets, high-resolution chart images, and the complete executive summary report.",
    )

    col_types = classify_columns(df)
    num_summary = compute_numeric_summary(df, col_types["numeric"])
    cat_summary = compute_categorical_summary(df, col_types["categorical"])
    _, corr_pairs = compute_correlation_analysis(df, col_types["numeric"])
    insights = generate_automated_insights(df)
    meta = get_dataset_metadata(df, st.session_state["file_name"], st.session_state["file_size_bytes"])
    report_md = generate_business_story_report(df, meta, insights, num_summary, cat_summary, corr_pairs)

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("1. Download Cleaned Dataset")
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Dataset as CSV",
            data=csv_bytes,
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )

        excel_buf = io.BytesIO()
        # Strip timezone info before exporting to Excel (openpyxl requirement)
        export_df = df.copy()
        for col in export_df.select_dtypes(include=["datetimetz"]).columns:
            export_df[col] = export_df[col].dt.tz_localize(None)
        with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
            export_df.to_excel(writer, index=False, sheet_name="Cleaned_Data")
            if not num_summary.empty:
                num_summary.to_excel(writer, index=False, sheet_name="Numeric_Summary")
            if not cat_summary.empty:
                cat_summary.to_excel(writer, index=False, sheet_name="Categorical_Summary")
        excel_buf.seek(0)

        st.download_button(
            label="Download Multi-Sheet Excel Workbook (.xlsx)",
            data=excel_buf.getvalue(),
            file_name="analytics_workbook.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    with c2:
        st.subheader("2. Download Executive Report")
        st.download_button(
            label="Download Business Report (Markdown .md)",
            data=report_md.encode("utf-8"),
            file_name="analytics_summary_report.md",
            mime="text/markdown",
            type="primary",
            use_container_width=True,
        )
        st.download_button(
            label="Download Business Report (Plain Text .txt)",
            data=report_md.encode("utf-8"),
            file_name="analytics_summary_report.txt",
            mime="text/plain",
            use_container_width=True,
        )

    st.divider()
    st.subheader("3. Quick Chart Image Exporter")
    ec1, ec2, ec3 = st.columns(3)
    all_cols = df.columns.tolist()
    with ec1:
        exp_chart = st.selectbox("Chart Type", CHART_TYPES, key="rep_chart")
    with ec2:
        exp_x = st.selectbox("X-Axis / Category", all_cols, key="rep_x")
    with ec3:
        y_opts = ["(None)"] + col_types["numeric"]
        exp_y = st.selectbox("Y-Axis (Numeric)", y_opts, index=1 if len(y_opts) > 1 else 0, key="rep_y")

    png_data = render_matplotlib_png(df, exp_chart, x_col=exp_x, y_col=exp_y)
    if png_data:
        st.image(png_data, caption=f"Export Preview: {exp_chart}", use_container_width=True)
        st.download_button(
            label=f"Download {exp_chart} Image (.png)",
            data=png_data,
            file_name=f"report_{exp_chart.lower().replace(' ', '_')}.png",
            mime="image/png",
        )
    else:
        st.info("Select compatible columns for the chosen chart type to preview and export its PNG image.")

    with st.expander("Preview Full Business Report", expanded=False):
        st.markdown(report_md)


# ---------------------------------------------------------------------------
# App Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    inject_custom_css()
    init_session_state()

    with st.sidebar:
        st.markdown("## 📊 InsightBI")
        st.caption("Interactive Data Analytics Studio")
        st.divider()

        nav = st.radio(
            "Navigation",
            [
                "Dashboard",
                "Upload Data",
                "Data Cleaning",
                "Data Analysis",
                "Visualizations",
                "Insights",
                "Reports",
            ],
            key="selected_nav",
        )

        st.divider()
        st.markdown("#### Quick Dataset Upload")
        sidebar_file = st.file_uploader(
            "Upload CSV or Excel",
            type=["csv", "xlsx", "xls"],
            key="sidebar_uploader",
        )
        if sidebar_file is not None:
            sb_sheet = None
            if sidebar_file.name.lower().endswith((".xlsx", ".xls")):
                try:
                    sheets = get_excel_sheet_names(sidebar_file.getvalue(), sidebar_file.name)
                    if len(sheets) > 1:
                        sb_sheet = st.selectbox("Excel Sheet", sheets, key="sb_sheet")
                    elif sheets:
                        sb_sheet = sheets[0]
                except Exception as exc:
                    st.error(f"Excel error: {exc}")
            handle_file_upload(sidebar_file, sheet_name=sb_sheet)

        if st.session_state["raw_df"] is not None:
            st.divider()
            st.success(f"Loaded: **{st.session_state['file_name']}**")
            st.session_state["use_cleaned"] = st.toggle(
                "Use Cleaned Dataset",
                value=st.session_state["use_cleaned"],
                help="Toggle between your cleaned dataset and the original raw upload.",
            )

    if nav == "Dashboard":
        page_dashboard()
    elif nav == "Upload Data":
        page_upload_data()
    elif nav == "Data Cleaning":
        page_data_cleaning()
    elif nav == "Data Analysis":
        page_data_analysis()
    elif nav == "Visualizations":
        page_visualizations()
    elif nav == "Insights":
        page_insights()
    elif nav == "Reports":
        page_reports()


if __name__ == "__main__":
    main()
