
import streamlit as st
import pandas as pd

from utils.data_loader import (
    save_uploaded_files,
    get_available_datasets,
    load_dataset,
    get_dataset_summary,
    load_gold_table,
    get_available_gold_tables
)

# ==================================================
# SIGNALSURE AI - DATA MANAGEMENT
# ==================================================

st.title("📊 Data Management")

st.markdown("### E-Commerce Data Management Workspace")

st.write(
    "Upload, inspect, integrate and prepare your "
    "e-commerce datasets for analysis."
)

st.divider()
st.divider()
st.subheader("Databricks Data")

try:
    gold_tables = get_available_gold_tables()

    if gold_tables:
        selected_table = st.selectbox(
            "Select Databricks Gold Table",
            gold_tables
        )

        if st.button("Load from Databricks"):
            df = load_gold_table(selected_table)
            st.session_state["databricks_dataset"] = df
            st.success(f"Loaded {len(df):,} records from Databricks.")
            st.dataframe(df.head(10),width="stretch")
    else:
        st.info("No Gold tables available.")

except Exception as e:
    st.error(f"Databricks loading failed: {e}")
# ==================================================
# 1. DATA UPLOAD
# ==================================================

st.subheader("📁 Upload Your Datasets")

uploaded_files = st.file_uploader(
    "Choose CSV files",
    type=["csv"],
    accept_multiple_files=True,
    help="Upload your Olist e-commerce CSV datasets."
)

if uploaded_files:

    if st.button("Save Datasets", type="primary"):

        saved_files = save_uploaded_files(uploaded_files)

        if saved_files:
            st.success(
                f"{len(saved_files)} dataset(s) saved successfully!"
            )
            st.rerun()
        else:
            st.warning(
                "No valid CSV datasets were saved. "
                "Please check your files."
            )

st.caption(
    "Datasets are stored locally in the data/raw folder."
)

st.divider()

# ==================================================
# 2. AVAILABLE DATASETS
# ==================================================

st.subheader("📚 Available Datasets")

available_datasets = get_available_datasets()

if not available_datasets:

    st.info(
        "No datasets available. Upload CSV files to begin."
    )

else:

    st.success(
        f"{len(available_datasets)} dataset(s) available."
    )

    selected_file = st.selectbox(
        "Select a dataset to explore",
        available_datasets
    )

    try:

        df = load_dataset(selected_file)

        # ==========================================
        # 3. DATASET OVERVIEW
        # ==========================================

        st.divider()
        st.subheader("📈 Dataset Overview")

        summary = get_dataset_summary(df)

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Rows",
            f"{summary['rows']:,}"
        )

        col2.metric(
            "Total Columns",
            f"{summary['columns']:,}"
        )

        col3.metric(
            "Missing Values",
            f"{summary['missing_values']:,}"
        )

        col4.metric(
            "Duplicate Rows",
            f"{summary['duplicate_rows']:,}"
        )

        st.caption(
            f"Memory Usage: {summary['memory_usage_mb']} MB"
        )

        # ==========================================
        # 4. DATASET PREVIEW
        # ==========================================

        st.divider()
        st.subheader("👀 Dataset Preview")

        rows = st.slider(
            "Number of rows to display",
            min_value=5,
            max_value=50,
            value=10
        )

        st.dataframe(
            df.head(rows),
            use_container_width=True
        )

        # ==========================================
        # 5. COLUMN INFORMATION
        # ==========================================

        st.divider()
        st.subheader("🔍 Column Information")

        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(
            column_info,
            use_container_width=True
        )

        # ==========================================
        # 6. STATISTICAL SUMMARY
        # ==========================================

        st.divider()
        st.subheader("📋 Statistical Summary")

        with st.expander("View Dataset Statistics"):

            st.dataframe(
                df.describe(include="all").T,
                use_container_width=True
            )

    except Exception as error:

        st.error(
            f"Dataset loading failed: {error}"
        )

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "SignalSure AI | E-Commerce Data Trust, "
    "Anomaly Detection & Predictive Analytics Platform"
)
