
import streamlit as st
import pandas as pd

from utils.data_loader import (
    save_uploaded_files,
    get_available_datasets,
    load_dataset,
    get_dataset_summary,
    load_gold_table,
    get_available_gold_tables,
)

# ==================================================
# SIGNALSURE AI - DATA MANAGEMENT
# ==================================================

st.title("📊 Data Management")
st.markdown("### E-Commerce Data Management Workspace")
st.write(
    "Upload, inspect, and prepare your e-commerce datasets "
    "for analysis. Choose one data source for the application."
)
st.divider()

# ==================================================
# 1. SELECT DATA SOURCE
# ==================================================

if "signalsure_active_source" not in st.session_state:
    st.session_state["signalsure_active_source"] = "Local CSV"

source_options = ["Local CSV", "Databricks"]
current_source = st.session_state.get(
    "signalsure_active_source", "Local CSV"
)

if current_source not in source_options:
    current_source = "Local CSV"

selected_source = st.radio(
    "Choose your data source",
    source_options,
    index=source_options.index(current_source),
    horizontal=True,
    key="signalsure_data_management_source",
)

# Clear old data when the source changes.
if selected_source != current_source:
    st.session_state.pop("signalsure_active_df", None)
    st.session_state.pop("signalsure_active_name", None)

st.session_state["signalsure_active_source"] = selected_source

# ==================================================
# 2. LOCAL CSV MODE
# ==================================================

if selected_source == "Local CSV":

    st.subheader("📁 Upload CSV Datasets")

    uploaded_files = st.file_uploader(
        "Choose CSV files",
        type=["csv"],
        accept_multiple_files=True,
        help="Upload Olist e-commerce CSV datasets.",
        key="signalsure_csv_uploader",
    )

    if uploaded_files:
        if st.button(
            "Save Datasets",
            type="primary",
            key="signalsure_save_uploads",
        ):
            try:
                saved_files = save_uploaded_files(uploaded_files)

                if saved_files:
                    st.success(
                        f"{len(saved_files)} dataset(s) saved successfully."
                    )
                    st.rerun()
                else:
                    st.warning("No valid CSV files were saved.")

            except Exception as error:
                st.error(f"Could not save files: {error}")

    st.caption(
        "Uploaded datasets are stored in the project's data/raw folder."
    )

    st.divider()
    st.subheader("📚 Available CSV Datasets")

    try:
        available_datasets = [
            name
            for name in get_available_datasets()
            if str(name).lower().endswith(".csv")
        ]
    except Exception as error:
        available_datasets = []
        st.error(f"Could not retrieve local datasets: {error}")

    if not available_datasets:
        st.info(
            "No local CSV datasets available. Upload CSV files to begin."
        )

    else:
        st.success(
            f"{len(available_datasets)} CSV dataset(s) available."
        )

        previous_name = st.session_state.get(
            "signalsure_active_name"
        )

        default_index = (
            available_datasets.index(previous_name)
            if previous_name in available_datasets
            else 0
        )

        selected_dataset = st.selectbox(
            "Select a dataset to explore",
            available_datasets,
            index=default_index,
            key="signalsure_local_dataset_choice",
        )

        try:
            df = load_dataset(selected_dataset)

            if not isinstance(df, pd.DataFrame):
                df = pd.DataFrame(df)

            st.session_state["signalsure_active_df"] = df
            st.session_state["signalsure_active_name"] = (
                selected_dataset
            )
            st.session_state["signalsure_active_source"] = "Local CSV"

            st.success(
                f"Loaded {len(df):,} rows from {selected_dataset}."
            )

        except Exception as error:
            st.error(f"Dataset loading failed: {error}")

# ==================================================
# 3. DATABRICKS MODE
# ==================================================

else:

    st.subheader("☁️ Databricks Gold Tables")

    try:
        gold_tables = get_available_gold_tables()

    except Exception as error:
        gold_tables = []
        st.error(f"Could not retrieve Gold tables: {error}")

    if not gold_tables:

        st.warning(
            "No accessible Gold tables found. "
            "Check your Databricks connection and secrets."
        )

    else:

        previous_table = st.session_state.get(
            "signalsure_active_name"
        )

        default_index = (
            gold_tables.index(previous_table)
            if previous_table in gold_tables
            else 0
        )

        selected_table = st.selectbox(
            "Select a Gold table",
            gold_tables,
            index=default_index,
            key="signalsure_gold_table_choice",
        )

        if st.button(
            "Load from Databricks",
            type="primary",
            key="signalsure_load_gold",
        ):
            try:
                loaded_df = load_gold_table(selected_table)

                if not isinstance(loaded_df, pd.DataFrame):
                    loaded_df = pd.DataFrame(loaded_df)

                st.session_state["signalsure_active_df"] = loaded_df
                st.session_state["signalsure_active_name"] = (
                    selected_table
                )
                st.session_state["signalsure_active_source"] = (
                    "Databricks"
                )

                st.success(
                    f"Loaded {len(loaded_df):,} rows from {selected_table}."
                )

            except Exception as error:
                st.error(
                    f"Databricks table loading failed: {error}"
                )

# ==================================================
# 4. DATASET OVERVIEW
# ==================================================

st.divider()
st.subheader("📈 Dataset Overview")

active_df = st.session_state.get("signalsure_active_df")
active_source = st.session_state.get(
    "signalsure_active_source", selected_source
)
active_name = st.session_state.get(
    "signalsure_active_name", ""
)

if isinstance(active_df, pd.DataFrame) and not active_df.empty:

    df = active_df
    summary = get_dataset_summary(df)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Rows",
        f"{summary.get('rows', len(df)):,}",
    )

    col2.metric(
        "Total Columns",
        f"{summary.get('columns', len(df.columns)):,}",
    )

    col3.metric(
        "Missing Values",
        f"{summary.get('missing_values', int(df.isna().sum().sum())):,}",
    )

    col4.metric(
        "Duplicate Rows",
        f"{summary.get('duplicate_rows', int(df.duplicated().sum())):,}",
    )

    memory_mb = summary.get(
        "memory_mb",
        summary.get("memory_usage_mb"),
    )

    if memory_mb is not None:
        st.caption(
            f"Memory Usage: {float(memory_mb):.2f} MB"
        )
    else:
        st.caption("Memory Usage: Not available")

    st.caption(
        f"Active Source: {active_source} | Dataset: {active_name}"
    )

    # ==================================================
    # 5. DATASET PREVIEW
    # ==================================================

    st.divider()
    st.subheader("👀 Dataset Preview")

    preview_max = max(1, min(50, len(df)))
    preview_default = min(10, preview_max)

    rows_to_display = st.slider(
        "Number of rows to display",
        min_value=1,
        max_value=preview_max,
        value=preview_default,
        key="signalsure_preview_rows",
    )

    st.dataframe(
        df.head(rows_to_display),
        use_container_width=True,
    )

    # ==================================================
    # 6. COLUMN INFORMATION
    # ==================================================

    st.divider()
    st.subheader("🔍 Column Information")

    column_info = pd.DataFrame(
        {
            "Column Name": df.columns.astype(str),
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isna().sum().values,
            "Unique Values": df.nunique(dropna=True).values,
        }
    )

    st.dataframe(
        column_info,
        use_container_width=True,
    )

    # ==================================================
    # 7. STATISTICAL SUMMARY
    # ==================================================

    st.divider()
    st.subheader("📋 Statistical Summary")

    with st.expander("View Dataset Statistics"):

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True,
        )

elif isinstance(active_df, pd.DataFrame) and active_df.empty:

    st.warning(
        "The selected dataset is empty. Please select another dataset."
    )

else:

    st.info(
        "Select a data source and load a dataset "
        "to begin exploring your data."
    )

# ==================================================
# 8. FOOTER
# ==================================================

st.divider()

st.caption(
    "SignalSure AI | E-Commerce Data Trust, "
    "Anomaly Detection & Predictive Analytics Platform"
)
