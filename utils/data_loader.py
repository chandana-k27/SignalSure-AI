"""Central data access for SignalSure AI (Databricks Gold + optional CSV)."""
from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import pandas as pd
import streamlit as st

from utils.databricks_connection import read_sql, quote_identifier

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

# The two-part names match the project's existing SQL usage:
# SELECT * FROM signalsure_ai.gold_monthly_sales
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

# Compatibility aliases for pages that request common raw Olist filenames.
# These aliases return the closest prepared Gold output; raw-only columns may
# not exist in the Gold table, so page calculations must use available columns.
ALIASES = {
    "olist_orders_dataset.csv": "gold_order_summary",
    "olist_order_payments_dataset.csv": "gold_payment_analysis",
    "olist_order_reviews_dataset.csv": "gold_review_analysis",
    "olist_order_items_dataset.csv": "gold_order_summary",
}


def _db_cfg():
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
    """Load a Gold table from Databricks. Cached for five minutes."""
    table = _qualified_table(table_name)
    return read_sql(f"SELECT * FROM {table}")


def get_available_gold_tables() -> list[str]:
    """Return the configured Gold tables that are actually queryable."""
    available = []
    for table in DEFAULT_GOLD_TABLES:
        try:
            load_gold_table(table)
            available.append(table)
        except Exception:
            # One missing table must not prevent the rest of the app loading.
            continue
    return available


def get_available_datasets() -> list[str]:
    """List local CSVs plus known Gold tables, without requiring uploads."""
    local = sorted(p.name for p in RAW_DATA_DIR.glob("*.csv")) if RAW_DATA_DIR.exists() else []
    # Keep this lightweight: do not query every Gold table during page startup.
    return list(dict.fromkeys(local + DEFAULT_GOLD_TABLES))


def load_dataset(file_name: str) -> pd.DataFrame:
    """Load a local CSV when present; otherwise load the mapped Gold table."""
    candidate = Path(file_name)
    if candidate.suffix.lower() == ".csv":
        local_path = RAW_DATA_DIR / candidate.name
        if local_path.exists():
            return pd.read_csv(local_path)
        table = ALIASES.get(candidate.name)
        if not table:
            raise FileNotFoundError(
                f"{candidate.name} is not present in data/raw and has no Gold-table mapping."
            )
        return load_gold_table(table)

    return load_gold_table(file_name)


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """Return a compact, safe summary for any loaded dataset."""
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()) if len(df) else 0,
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 ** 2), 2),
    }


def clear_data_cache() -> None:
    """Clear Streamlit's cached Gold-table results after a refresh."""
    load_gold_table.clear()
