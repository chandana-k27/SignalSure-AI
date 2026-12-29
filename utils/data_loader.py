"""Central data access for SignalSure AI (Databricks Gold + optional CSV)."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from utils.databricks_connection import read_sql, quote_identifier

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_GOLD_TABLES = [
    "gold_order_summary",
    "gold_monthly_sales",
    "gold_category_performance",
    "gold_state_performance",
    "gold_payment_analysis",
    "gold_review_analysis",
    "gold_data_quality",
    "gold_payment_anomalies",
    "gold_forecast_metrics",
    "gold_weekly_predictions",
]

ALIASES = {
    "olist_orders_dataset.csv": "gold_order_summary",
    "olist_order_payments_dataset.csv": "gold_payment_analysis",
    "olist_order_reviews_dataset.csv": "gold_review_analysis",
    "olist_order_items_dataset.csv": "gold_order_summary",
}


def _db_cfg() -> dict[str, str]:
    try:
        cfg = st.secrets["databricks"]
        return {
            "catalog": str(cfg.get("catalog", "signalsure_ai")).strip(),
            "schema": str(cfg.get("schema", "")).strip(),
        }
    except Exception:
        return {"catalog": "signalsure_ai", "schema": ""}


def _qualified_table(table_name: str) -> str:
    name = ALIASES.get(table_name, table_name)
    if name.endswith(".csv"):
        name = Path(name).stem
    if "." in name:
        return quote_identifier(name)
    cfg = _db_cfg()
    parts = [cfg["catalog"]]
    if cfg["schema"]:
        parts.append(cfg["schema"])
    parts.append(name)
    return quote_identifier(".".join(parts))


@st.cache_data(ttl=300, show_spinner=False)
def load_gold_table(table_name: str) -> pd.DataFrame:
    """Read a configured Gold table from Databricks; cache for five minutes."""
    return read_sql(f"SELECT * FROM {_qualified_table(table_name)}")


def get_available_gold_tables() -> list[str]:
    """Return Gold tables that can currently be queried."""
    available = []
    for table in DEFAULT_GOLD_TABLES:
        try:
            load_gold_table(table)
            available.append(table)
        except Exception:
            continue
    return available


def get_available_datasets() -> list[str]:
    """List local CSV files and configured Gold tables without querying Databricks."""
    local = sorted(p.name for p in RAW_DATA_DIR.glob("*.csv"))
    return list(dict.fromkeys(local + DEFAULT_GOLD_TABLES))


def save_uploaded_files(uploaded_files) -> list[str]:
    """Save Streamlit-uploaded CSV files into data/raw and return saved names."""
    saved_files: list[str] = []
    if not uploaded_files:
        return saved_files

    for uploaded_file in uploaded_files:
        filename = Path(uploaded_file.name).name
        if not filename.lower().endswith(".csv"):
            raise ValueError(f"Only CSV files are supported: {filename}")
        destination = RAW_DATA_DIR / filename
        destination.write_bytes(uploaded_file.getvalue())
        saved_files.append(filename)

    return saved_files


def load_dataset(file_name: str) -> pd.DataFrame:
    """Load a local CSV if present; otherwise use its mapped Databricks Gold table."""
    candidate = Path(file_name)
    if candidate.suffix.lower() == ".csv":
        local_path = RAW_DATA_DIR / candidate.name
        if local_path.exists():
            return pd.read_csv(local_path)
        table = ALIASES.get(candidate.name)
        if not table:
            raise FileNotFoundError(
                f"{candidate.name} is not in data/raw and has no Gold-table mapping."
            )
        return load_gold_table(table)
    return load_gold_table(file_name)


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """Return a compact summary for a DataFrame."""
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()) if len(df) else 0,
        "memory_usage_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 ** 2), 2),
    }


def clear_data_cache() -> None:
    """Clear cached Databricks results after data refresh."""
    load_gold_table.clear()
def save_processed_dataset(df, file_name):
    file_path = PROCESSED_DATA_DIR / file_name
    df.to_csv(file_path, index=False)
    return file_path
