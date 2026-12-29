
from pathlib import Path
import pandas as pd
import streamlit as st


# ==========================================
# SIGNALSURE AI - DATA LOADER
# ==========================================

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"


# ==========================================
# CREATE REQUIRED DIRECTORIES
# ==========================================

def create_data_directories():
    """Create data folders if they do not exist."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# GET AVAILABLE DATASETS
# ==========================================

def get_available_datasets():
    """Return all CSV datasets stored in raw data."""

    create_data_directories()

    return sorted([
        file.name
        for file in RAW_DATA_DIR.glob("*.csv")
        if file.is_file()
    ])


# ==========================================
# LOAD CSV DATASET
# ==========================================

def load_dataset(file_name):
    """Load a CSV dataset from the raw data folder."""

    create_data_directories()

    file_path = RAW_DATA_DIR / Path(file_name).name

    if not file_path.is_file() or file_path.suffix.lower() != ".csv":
        raise FileNotFoundError(
            f"Dataset not found: {file_name}"
        )

    try:
        return pd.read_csv(file_path, low_memory=False)

    except Exception as error:
        raise ValueError(
            f"Unable to read {file_name}: {error}"
        ) from error


# ==========================================
# SAVE UPLOADED DATASETS
# ==========================================

def save_uploaded_files(uploaded_files):
    """Save uploaded CSV files into the raw data folder."""

    create_data_directories()

    saved_files = []

    for uploaded_file in uploaded_files:

        if not uploaded_file.name.lower().endswith(".csv"):
            continue

        file_name = Path(uploaded_file.name).name
        file_path = RAW_DATA_DIR / file_name

        try:
            uploaded_file.seek(0)

            # Validate CSV before saving
            df = pd.read_csv(
                uploaded_file,
                low_memory=False
            )

            if df.empty:
                continue

            df.to_csv(file_path, index=False)

            saved_files.append(file_name)

        except Exception as error:
            st.error(
                f"Error processing {file_name}: {error}"
            )

    return saved_files


# ==========================================
# LOAD STREAMLIT UPLOAD DIRECTLY
# ==========================================

def load_uploaded_csv(uploaded_file):
    """Read an uploaded CSV without saving it."""

    try:
        uploaded_file.seek(0)

        return pd.read_csv(
            uploaded_file,
            low_memory=False
        )

    except Exception as error:
        raise ValueError(
            f"Could not load uploaded CSV: {error}"
        ) from error


# ==========================================
# DATASET INFORMATION
# ==========================================

def get_dataset_summary(df):
    """Generate basic dataset statistics."""

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2),
            2
        )
    }


# ==========================================
# SAVE PROCESSED DATA
# ==========================================

def save_processed_dataset(df, file_name):
    """Save cleaned data into processed folder."""

    create_data_directories()

    safe_name = Path(file_name).stem + ".csv"
    file_path = PROCESSED_DATA_DIR / safe_name

    df.to_csv(file_path, index=False)

    return file_path


# Initialize folders
create_data_directories()

# ==========================================
# DATABRICKS GOLD DATA LOADER
# ==========================================

from utils.databricks_connection import read_sql

GOLD_TABLES = {
    "Order Summary": "gold_order_summary",
    "Monthly Sales": "gold_monthly_sales",
    "Category Performance": "gold_category_performance",
    "State Performance": "gold_state_performance",
    "Payment Analysis": "gold_payment_analysis",
    "Review Analysis": "gold_review_analysis",
    "Data Quality": "gold_data_quality",
    "Payment Anomalies": "gold_payment_anomalies",
    "Forecast Metrics": "gold_forecast_metrics",
    "Weekly Predictions": "gold_weekly_predictions",
}


@st.cache_data(ttl=300, show_spinner=False)
def load_gold_table(table_name):
    """Load an approved Gold table from Databricks."""

    if table_name not in GOLD_TABLES.values():
        raise ValueError(f"Unknown Gold table: {table_name}")

    query = f"SELECT * FROM workspace.signalsure_ai.{table_name}"

    try:
        return read_sql(query)

    except Exception as error:
        raise RuntimeError(
            f"Unable to load Databricks table {table_name}: {error}"
        ) from error


def get_available_gold_tables():
    """Return available SignalSure AI Gold table names."""
    return list(GOLD_TABLES.values())
