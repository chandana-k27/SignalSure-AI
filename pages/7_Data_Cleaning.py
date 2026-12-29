
import streamlit as st
import pandas as pd

from utils.data_loader import load_dataset, save_processed_dataset
from utils.data_cleaning import clean_orders_data, get_data_summary
from utils.data_loader import load_gold_table
from utils.databricks_connection import read_sql
st.set_page_config(
    page_title="SignalSure AI - Data Cleaning",
    page_icon="🧹",
    layout="wide"
)

st.title("🧹 Data Cleaning & Processing")
st.caption("Prepare reliable data for analytics and prediction.")

st.info(
    "The original raw dataset is preserved. "
    "Cleaning is performed on a separate copy."
)

# Load raw dataset
try:
    raw_df = st.session_state.get("bronze_orders")

    if raw_df is None:
        raw_df = load_dataset("olist_orders_dataset.csv")

except Exception as error:
    st.error(f"Could not load dataset: {error}")
    st.stop()
st.subheader("1. Original Dataset")

before = get_data_summary(raw_df)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Rows", f"{before['rows']:,}")
c2.metric("Columns", before["columns"])
c3.metric("Missing Values", f"{before['missing_values']:,}")
c4.metric("Duplicate Rows", f"{before['duplicate_rows']:,}")

with st.expander("Preview Original Data"):
    st.dataframe(raw_df.head(10), use_container_width=True)

# Run cleaning
st.subheader("2. Run Cleaning Engine")

if st.button("Run Data Cleaning", type="primary"):
    cleaned_df, report = clean_orders_data(raw_df)

    st.session_state["cleaned_orders"] = cleaned_df
    st.session_state["cleaning_report"] = report

    st.success("Data cleaning completed successfully!")

# Show results
if "cleaned_orders" in st.session_state:

    cleaned_df = st.session_state["cleaned_orders"]
    report = st.session_state["cleaning_report"]
    after = report["after"]

    st.subheader("3. Cleaning Results")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows After Cleaning", f"{after['rows']:,}")
    c2.metric("Columns", after["columns"])
    c3.metric("Missing Values", f"{after['missing_values']:,}")
    c4.metric("Duplicate Rows", f"{after['duplicate_rows']:,}")

    st.write("### Before vs After")

    comparison = pd.DataFrame({
        "Metric": ["Rows", "Missing Values", "Duplicate Rows"],
        "Before": [
            report["before"]["rows"],
            report["before"]["missing_values"],
            report["before"]["duplicate_rows"]
        ],
        "After": [
            after["rows"],
            after["missing_values"],
            after["duplicate_rows"]
        ]
    })

    st.dataframe(comparison, use_container_width=True)

    st.write("### Cleaning Activity Log")

    for item in report["cleaning_log"]:
        st.write("•", item)

    st.write("### Cleaned Dataset Preview")
    st.dataframe(cleaned_df.head(10), use_container_width=True)

    st.subheader("4. Save Cleaned Dataset")

    if st.button("Save to Processed Data"):
        try:
            save_processed_dataset(
                cleaned_df,
                "olist_orders_cleaned.csv"
            )
            st.success("Saved to data/processed successfully!")
        except Exception as error:
            st.error(f"Save failed: {error}")

    st.download_button(
        "Download Cleaned CSV",
        data=cleaned_df.to_csv(index=False).encode("utf-8"),
        file_name="olist_orders_cleaned.csv",
        mime="text/csv"
    )
st.divider()
st.subheader("Databricks Bronze Data")

if st.button("Load Raw Orders from Bronze"):
    try:
        bronze_df = read_sql(
            "SELECT * FROM workspace.signalsure_ai.bronze_orders"
        )
        st.session_state["bronze_orders"] = bronze_df
        st.success(f"Loaded {len(bronze_df):,} raw records from Bronze.")
    except Exception as error:
        st.error(f"Bronze loading failed: {error}")

if "bronze_orders" in st.session_state:
    st.dataframe(
        st.session_state["bronze_orders"].head(10),
        use_container_width=True
    )

st.divider()
st.subheader("Databricks Silver Data")

if st.button("Load Orders from Databricks"):
    try:
        silver_df = read_sql(
            "SELECT * FROM workspace.signalsure_ai.silver_orders"
        )
        st.session_state["silver_orders"] = silver_df
        st.success(f"Loaded {len(silver_df):,} records from Databricks Silver.")

    except Exception as error:
        st.error(f"Databricks loading failed: {error}")

if "silver_orders" in st.session_state:
    st.dataframe(
        st.session_state["silver_orders"].head(10),
        use_container_width=True
    )