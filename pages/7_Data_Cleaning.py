
import streamlit as st
import pandas as pd

from utils.data_loader import (
    load_dataset,
    save_processed_dataset
)
from utils.data_cleaning import (
    clean_orders_data,
    get_data_summary
)
from utils.databricks_connection import read_sql


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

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


# --------------------------------------------------
# 2. SELECT DATA SOURCE
# --------------------------------------------------

previous_source = st.session_state.get(
    "signalsure_active_source",
    "Local CSV"
)

source = st.radio(
    "Select data source",
    ["Local CSV", "Databricks"],
    index=1 if str(previous_source).lower() == "databricks" else 0,
    horizontal=True
)

st.session_state["signalsure_active_source"] = source


# --------------------------------------------------
# 3. LOAD ORIGINAL DATA
# --------------------------------------------------

raw_df = None

if source == "Local CSV":

    try:
        raw_df = load_dataset("olist_orders_dataset.csv")

        if raw_df is None or raw_df.empty:
            st.error("Local orders dataset is empty.")
            st.stop()

        st.success("Local CSV orders dataset loaded.")

    except Exception as error:
        st.error(f"Could not load local dataset: {error}")
        st.stop()

else:

    st.subheader("Databricks Bronze Data")

    if st.button("Load Raw Orders from Bronze", type="primary"):

        try:
            bronze_df = read_sql(
                "SELECT * FROM workspace.signalsure_ai.bronze_orders"
            )

            if bronze_df.empty:
                st.error("Bronze orders table is empty.")
            else:
                st.session_state["signalsure_bronze_orders"] = bronze_df
                st.success(
                    f"Loaded {len(bronze_df):,} Bronze records."
                )

        except Exception as error:
            st.error(f"Bronze loading failed: {error}")

    raw_df = st.session_state.get("signalsure_bronze_orders")

    if raw_df is None:
        st.warning("Load the Bronze orders table to continue.")
        st.stop()


# --------------------------------------------------
# 4. ORIGINAL DATASET SUMMARY
# --------------------------------------------------

st.divider()
st.subheader("1. Original Dataset")

before = get_data_summary(raw_df)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Rows", f"{before['rows']:,}")
c2.metric("Columns", before["columns"])
c3.metric("Missing Values", f"{before['missing_values']:,}")
c4.metric("Duplicate Rows", f"{before['duplicate_rows']:,}")

with st.expander("Preview Original Data"):
    st.dataframe(
        raw_df.head(10),
        width="stretch"
    )


# --------------------------------------------------
# 5. RUN CLEANING ENGINE
# --------------------------------------------------

st.divider()
st.subheader("2. Run Cleaning Engine")

if st.button("Run Data Cleaning", type="primary"):

    try:
        cleaned_df, report = clean_orders_data(raw_df)

        st.session_state["signalsure_cleaned_orders"] = cleaned_df
        st.session_state["signalsure_cleaning_report"] = report
        st.session_state["signalsure_cleaning_source"] = source

        st.success("Data cleaning completed successfully!")

    except Exception as error:
        st.error(f"Data cleaning failed: {error}")


# --------------------------------------------------
# 6. DISPLAY CLEANING RESULTS
# --------------------------------------------------

cleaned_df = st.session_state.get(
    "signalsure_cleaned_orders"
)

report = st.session_state.get(
    "signalsure_cleaning_report"
)

result_source = st.session_state.get(
    "signalsure_cleaning_source"
)

if (
    cleaned_df is not None
    and report is not None
    and result_source == source
):

    after = report["after"]

    st.divider()
    st.subheader("3. Cleaning Results")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Rows After Cleaning",
        f"{after['rows']:,}"
    )

    c2.metric(
        "Columns",
        after["columns"]
    )

    c3.metric(
        "Missing Values",
        f"{after['missing_values']:,}"
    )

    c4.metric(
        "Duplicate Rows",
        f"{after['duplicate_rows']:,}"
    )

    st.write("### Before vs After")

    comparison = pd.DataFrame({
        "Metric": [
            "Rows",
            "Missing Values",
            "Duplicate Rows"
        ],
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

    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True
    )

    st.write("### Cleaning Activity Log")

    for item in report["cleaning_log"]:
        st.write("•", item)

    st.caption(
        f"Total rows removed: {report['rows_removed']:,}"
    )

    st.write("### Cleaned Dataset Preview")

    st.dataframe(
        cleaned_df.head(10),
        width="stretch"
    )

    # --------------------------------------------------
    # 7. SAVE AND DOWNLOAD
    # --------------------------------------------------

    st.divider()
    st.subheader("4. Save Cleaned Dataset")

    if source == "Local CSV":

        if st.button("Save to Processed Data"):

            try:
                save_processed_dataset(
                    cleaned_df,
                    "olist_orders_cleaned.csv"
                )

                st.success(
                    "Cleaned dataset saved to data/processed."
                )

            except Exception as error:
                st.error(f"Save failed: {error}")

    else:

        st.info(
            "Databricks source selected. The cleaned Bronze data "
            "can be downloaded here, but this page does not write "
            "to the Silver table."
        )

    st.download_button(
        "Download Cleaned CSV",
        data=cleaned_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="olist_orders_cleaned.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# 8. EXISTING SILVER DATA
# --------------------------------------------------

if source == "Databricks":

    st.divider()
    st.subheader("5. Existing Databricks Silver Data")

    if st.button("Load Orders from Silver"):

        try:
            silver_df = read_sql(
                "SELECT * FROM workspace.signalsure_ai.silver_orders"
            )

            if silver_df.empty:
                st.warning("Silver orders table is empty.")
            else:
                st.session_state["signalsure_silver_orders"] = silver_df

                st.success(
                    f"Loaded {len(silver_df):,} Silver records."
                )

        except Exception as error:
            st.error(f"Silver loading failed: {error}")

    silver_df = st.session_state.get(
        "signalsure_silver_orders"
    )

    if silver_df is not None:

        st.write("Silver Dataset Preview")

        st.dataframe(
            silver_df.head(10),
            width="stretch"
        )

        st.caption(
            "This is the existing Silver table, not a newly "
            "written result from the cleaning operation above."
        )


# --------------------------------------------------
# 9. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "SignalSure AI | Data Cleaning & Processing Module"
)
