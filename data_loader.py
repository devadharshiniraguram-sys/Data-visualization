"""
data_loader.py
Handles uploading, parsing, and inspecting CSV and Excel datasets.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def format_file_size(num_bytes: int) -> str:
    """Convert byte size into a human-readable string (KB, MB, GB)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    for unit in ("KB", "MB", "GB"):
        num_bytes /= 1024.0
        if num_bytes < 1024.0:
            return f"{num_bytes:.2f} {unit}"
    return f"{num_bytes:.2f} TB"


def get_excel_sheet_names(file_bytes: bytes, file_name: str) -> List[str]:
    """Return sheet names for an uploaded Excel workbook."""
    engine = "openpyxl" if file_name.lower().endswith(".xlsx") else None
    excel_file = pd.ExcelFile(io.BytesIO(file_bytes), engine=engine)
    return list(excel_file.sheet_names)


def load_dataset(
    file_bytes: bytes,
    file_name: str,
    sheet_name: Optional[str] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Read a CSV or Excel file from raw bytes into a Pandas DataFrame.

    Returns:
        (DataFrame, error_message). If successful, error_message is None.
    """
    lower_name = file_name.lower()

    try:
        if lower_name.endswith(".csv"):
            df = _read_csv_with_fallback(file_bytes)
        elif lower_name.endswith((".xlsx", ".xls")):
            engine = "openpyxl" if lower_name.endswith(".xlsx") else None
            df = pd.read_excel(
                io.BytesIO(file_bytes),
                sheet_name=sheet_name if sheet_name else 0,
                engine=engine,
            )
        else:
            return None, "Unsupported file format. Please upload a .csv, .xlsx, or .xls file."

        if df is None or df.empty:
            return None, "The uploaded dataset is empty (0 rows). Please upload a file containing data."

        if df.shape[1] == 0:
            return None, "The uploaded dataset has no columns."

        # Ensure column names are clean strings
        df.columns = [str(col).strip() for col in df.columns]
        df = detect_and_parse_dates(df)
        return df, None

    except Exception as exc:
        return None, f"Could not read '{file_name}': {exc}"


def _read_csv_with_fallback(file_bytes: bytes) -> pd.DataFrame:
    """Attempt reading CSV bytes with common encodings and separator inference."""
    encodings = ("utf-8", "utf-8-sig", "latin1", "cp1252")
    last_error: Optional[Exception] = None

    for enc in encodings:
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.ParserError:
            # Try automatic delimiter sniffing with Python engine
            try:
                return pd.read_csv(io.BytesIO(file_bytes), encoding=enc, sep=None, engine="python")
            except Exception as exc:
                last_error = exc

    if last_error is not None:
        raise last_error
    raise ValueError("Unable to decode the CSV file.")


def detect_and_parse_dates(df: pd.DataFrame, sample_size: int = 100) -> pd.DataFrame:
    """
    Safely convert string columns that clearly represent dates/timestamps into datetime64.
    Avoids converting purely numeric or regular categorical text columns.
    """
    result = df.copy()
    date_keywords = ("date", "time", "timestamp", "day", "month", "year", "created", "updated")

    for col in result.select_dtypes(include=["object", "string"]).columns:
        non_null = result[col].dropna().astype(str).str.strip()
        if non_null.empty:
            continue

        # Skip columns that are purely numeric strings
        if non_null.head(sample_size).str.fullmatch(r"-?\d+(\.\d+)?").all():
            continue

        col_lower = str(col).lower()
        looks_like_date_name = any(k in col_lower for k in date_keywords)
        sample = non_null.head(sample_size)
        has_date_separators = sample.str.contains(r"[-/:]", regex=True).mean() > 0.7

        if not (looks_like_date_name or has_date_separators):
            continue

        parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
        success_rate = parsed.notna().mean()
        if success_rate >= 0.85:
            result[col] = pd.to_datetime(result[col], errors="coerce", format="mixed")

    return result


def get_dataset_metadata(df: pd.DataFrame, file_name: str, file_size_bytes: int) -> Dict[str, Any]:
    """Collect structural metadata and data types summary for a DataFrame."""
    rows, cols = df.shape
    missing_total = int(df.isna().sum().sum())
    duplicate_total = int(df.duplicated().sum())
    memory_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024))

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64", "datetimetz"]).columns.tolist()
    bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()
    categorical_cols = [
        c for c in df.columns if c not in numeric_cols and c not in datetime_cols and c not in bool_cols
    ]

    schema_rows = []
    for col in df.columns:
        non_null_count = int(df[col].notna().sum())
        missing_count = int(df[col].isna().sum())
        unique_count = int(df[col].nunique(dropna=True))
        sample_val = df[col].dropna().iloc[0] if non_null_count > 0 else "N/A"
        schema_rows.append(
            {
                "Column Name": col,
                "Data Type": str(df[col].dtype),
                "Role": (
                    "Numeric"
                    if col in numeric_cols
                    else "Datetime"
                    if col in datetime_cols
                    else "Boolean"
                    if col in bool_cols
                    else "Categorical / Text"
                ),
                "Non-Null": non_null_count,
                "Missing": missing_count,
                "Unique Values": unique_count,
                "Sample Value": str(sample_val)[:50],
            }
        )

    return {
        "file_name": file_name,
        "file_size": format_file_size(file_size_bytes),
        "rows": rows,
        "columns": cols,
        "missing_total": missing_total,
        "missing_pct": (missing_total / (rows * cols) * 100.0) if rows * cols > 0 else 0.0,
        "duplicate_total": duplicate_total,
        "memory_mb": memory_mb,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "datetime_cols": datetime_cols,
        "bool_cols": bool_cols,
        "schema_df": pd.DataFrame(schema_rows),
    }
