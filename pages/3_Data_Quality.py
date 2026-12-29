
import streamlit as st
import pandas as pd
import plotly.express as px

from utils.data_loader import get_available_datasets, load_dataset,load_gold_table

st.set_page_config(page_title="Data Quality & Trust", layout="wide")

st.title("🛡️ Data Quality & Trust")
st.caption("Comprehensive profiling, validation and data trust assessment.")
st.divider()
st.subheader("Databricks Data Quality Summary")

try:
    gold_quality = load_gold_table("gold_data_quality")

    if not gold_quality.empty:
        total_records = gold_quality["Total_Rows"].sum()
        total_missing = gold_quality["Total_Missing"].sum()
        duplicate_rows = gold_quality["Duplicate_Rows"].sum()

        trust_score = (
            (gold_quality["Trust_Score"] * gold_quality["Total_Rows"]).sum()
                / total_records if total_records else 0
        )

        a, b, c, d = st.columns(4)

        a.metric("Total Records", f"{int(total_records):,}")
        b.metric("Total Missing", f"{int(total_missing):,}")
        c.metric("Duplicate Rows", f"{int(duplicate_rows):,}")
        d.metric("Trust Score", f"{trust_score:.2f}/100")

        st.dataframe(gold_quality, width="stretch")
        st.success("Quality summary loaded from Databricks.")

    else:
        st.warning("Databricks quality table is empty.")

except Exception as e:
    st.error(f"Could not load Databricks quality data: {e}")
    

st.divider()
# --------------------------------------------------
# 1. DATASET SELECTION
# --------------------------------------------------

files = get_available_datasets()

if not files:
    st.warning("No datasets found. Upload CSV files in Data Management.")
    st.stop()

selected_file = st.selectbox("Select Dataset", files)
df = load_dataset(selected_file).copy()

rows, cols = df.shape

if rows == 0:
    st.warning("This dataset is empty.")
    st.stop()

# --------------------------------------------------
# 2. DATASET PROFILE
# --------------------------------------------------

st.subheader("Dataset Overview")

a, b, c, d = st.columns(4)
a.metric("Total Records", f"{rows:,}")
b.metric("Total Columns", f"{cols:,}")
c.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
d.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")

# --------------------------------------------------
# 3. MISSING VALUE ANALYSIS
# --------------------------------------------------

missing_mask = df.isna()
expected_mask = pd.DataFrame(False, index=df.index, columns=df.columns)

# Optional review feedback
for col in ["review_comment_title", "review_comment_message"]:
    if col in df.columns:
        expected_mask[col] = missing_mask[col]

# Order-specific business rules
if "order_status" in df.columns:
    status = df["order_status"].astype("string").str.lower()

    if "order_delivered_customer_date" in df.columns:
        expected_mask["order_delivered_customer_date"] = (
            missing_mask["order_delivered_customer_date"]
            & status.ne("delivered").fillna(False)
        )

    if "order_delivered_carrier_date" in df.columns:
        not_shipped = status.isin([
            "canceled", "unavailable", "invoiced",
            "processing", "created", "approved"
        ])
        expected_mask["order_delivered_carrier_date"] = (
            missing_mask["order_delivered_carrier_date"]
            & not_shipped
        )

    if "order_approved_at" in df.columns:
        expected_mask["order_approved_at"] = (
            missing_mask["order_approved_at"]
            & status.isin(["canceled", "unavailable"])
        )

unexpected_mask = missing_mask & ~expected_mask

total_missing = int(missing_mask.sum().sum())
expected_missing = int(expected_mask.sum().sum())
unexpected_missing = int(unexpected_mask.sum().sum())
affected_rows = int(unexpected_mask.any(axis=1).sum())

# --------------------------------------------------
# 4. DUPLICATE DETECTION
# --------------------------------------------------

duplicate_rows = int(df.duplicated().sum())

# Dataset-specific business keys
business_keys = {
    "customers": ["customer_id"],
    "orders": ["order_id"],
    "order_items": ["order_id", "order_item_id"],
    "payments": ["order_id", "payment_sequential"],
    "reviews": ["review_id"],
    "products": ["product_id"],
    "sellers": ["seller_id"],
    "geolocation": ["geolocation_zip_code_prefix",
                    "geolocation_lat", "geolocation_lng"]
}

dataset_type = selected_file.lower().replace(
    "olist_", ""
).replace("_dataset.csv", "")

key_columns = business_keys.get(dataset_type, [])
available_keys = [c for c in key_columns if c in df.columns]

duplicate_key_count = 0

if available_keys:
    duplicate_key_count = int(
        df.duplicated(subset=available_keys, keep="first").sum()
    )

# --------------------------------------------------
# 5. DATA VALIDATION
# --------------------------------------------------

invalid_details = []
checked_values = 0
invalid_values = 0

for col in df.columns:
    name = col.lower()
    series = df[col]

    # Negative numeric values
    numeric_words = [
        "price", "payment", "freight", "quantity",
        "weight", "length", "height", "width"
    ]

    if (
        any(word in name for word in numeric_words)
        and pd.api.types.is_numeric_dtype(series)
    ):
        values = series.dropna()
        bad = values < 0
        checked_values += len(values)
        count = int(bad.sum())

        if count:
            invalid_details.append({
                "Column": col,
                "Issue": "Negative values",
                "Invalid Records": count
            })
            invalid_values += count

    # Review score must be between 1 and 5
    if name == "review_score":
        values = pd.to_numeric(series, errors="coerce").dropna()
        bad = ~values.between(1, 5)
        checked_values += len(values)
        count = int(bad.sum())

        if count:
            invalid_details.append({
                "Column": col,
                "Issue": "Score outside 1–5",
                "Invalid Records": count
            })
            invalid_values += count

    # Date parsing checks
    if name.endswith("_at") or "date" in name:
        values = series.dropna()
        parsed = pd.to_datetime(values, errors="coerce")
        bad = parsed.isna()
        checked_values += len(values)
        count = int(bad.sum())

        if count:
            invalid_details.append({
                "Column": col,
                "Issue": "Invalid date format",
                "Invalid Records": count
            })
            invalid_values += count

# --------------------------------------------------
# 6. TRUST SCORE
# --------------------------------------------------

total_cells = max(df.size, 1)
eligible_cells = max(total_cells - expected_missing, 1)

completeness = (
    1 - unexpected_missing / eligible_cells
) * 100

uniqueness = (
    1 - duplicate_key_count / max(rows, 1)
) * 100 if available_keys else (
    1 - duplicate_rows / max(rows, 1)
) * 100

validity_applicable = checked_values > 0

validity = (
    1 - invalid_values / checked_values
) * 100 if validity_applicable else None

# Weighted score, excluding dimensions that cannot be assessed
dimensions = [
    (completeness, 0.40),
    (uniqueness, 0.30)
]

if validity is not None:
    dimensions.append((validity, 0.30))

weight_total = sum(weight for _, weight in dimensions)

score = round(
    sum(value * weight for value, weight in dimensions)
    / weight_total,
    3
)

# --------------------------------------------------
# 7. QUALITY DASHBOARD
# --------------------------------------------------

st.divider()
st.subheader("Data Trust Dashboard")

a, b, c, d = st.columns(4)

a.metric("Data Trust Score", f"{score:.3f}/100")
b.metric("Missing Values", f"{total_missing:,}")
c.metric("Duplicate Rows", f"{duplicate_rows:,}")
d.metric("Invalid Values", f"{invalid_values:,}")

if score >= 95:
    st.success(f"Excellent data quality — {score}/100")
elif score >= 85:
    st.info(f"Good data quality — {score}/100")
elif score >= 70:
    st.warning(f"Moderate data quality — {score}/100")
else:
    st.error(f"Poor data quality — {score}/100")

st.progress(score / 100)

st.caption(
    "Score weights: Completeness 40%, Uniqueness 30%, "
    "Validity 30%. Unavailable dimensions are excluded "
    "and remaining weights are proportionally adjusted."
)

# --------------------------------------------------
# 8. SCORE BREAKDOWN
# --------------------------------------------------

st.subheader("Quality Score Breakdown")

score_data = pd.DataFrame({
    "Dimension": ["Completeness", "Uniqueness", "Validity"],
    "Score": [
        round(completeness, 2),
        round(uniqueness, 2),
        round(validity, 2) if validity is not None else 0
    ]
})

if validity is None:
    st.info("Validity score is unavailable: no applicable values were tested.")

fig = px.bar(
    score_data,
    x="Dimension",
    y="Score",
    range_y=[0, 100],
    text="Score",
    title="Quality Dimension Scores"
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# 9. COLUMN-WISE ANALYSIS
# --------------------------------------------------

st.subheader("Column-wise Quality Analysis")

quality = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Missing": missing_mask.sum().values,
    "Expected Missing": expected_mask.sum().values,
    "Unexpected Missing": unexpected_mask.sum().values,
    "Missing %": (missing_mask.mean() * 100).round(2).values
})

quality["Classification"] = quality.apply(
    lambda r: (
        "Needs Review" if r["Unexpected Missing"] > 0
        else "Expected Missing" if r["Missing"] > 0
        else "Complete"
    ),
    axis=1
)

a, b, c = st.columns(3)
a.metric("Expected Missing", f"{expected_missing:,}")
b.metric("Unexpected Missing", f"{unexpected_missing:,}")
c.metric("Affected Records", f"{affected_rows:,}")

st.dataframe(quality, use_container_width=True, hide_index=True)

# --------------------------------------------------
# 10. MISSING VALUE INVESTIGATION
# --------------------------------------------------

st.subheader("Missing Value Investigation")

columns_with_missing = quality.loc[
    quality["Missing"] > 0, "Column"
].tolist()

if columns_with_missing:
    selected_column = st.selectbox(
        "Choose a column to investigate",
        columns_with_missing,
        key="missing_investigation"
    )

    missing_records = df[df[selected_column].isna()]

    st.metric("Missing Records", f"{len(missing_records):,}")

    if "order_status" in df.columns:
        st.write("Missing Records by Order Status")
        st.dataframe(
            missing_records["order_status"]
            .value_counts(dropna=False)
            .rename_axis("Order Status")
            .reset_index(name="Records"),
            use_container_width=True,
            hide_index=True
        )

    st.write("Sample Affected Records")
    st.dataframe(
        missing_records.head(20),
        use_container_width=True
    )
else:
    st.success("No missing values found.")

# --------------------------------------------------
# 11. DUPLICATE INVESTIGATION
# --------------------------------------------------

st.subheader("Duplicate Investigation")

st.write(f"Completely duplicate rows: {duplicate_rows:,}")

if available_keys:
    st.write(f"Business key: {', '.join(available_keys)}")
    st.write(f"Duplicate business key records: {duplicate_key_count:,}")

    duplicate_data = df[
        df.duplicated(subset=available_keys, keep=False)
    ]

    if not duplicate_data.empty:
        st.dataframe(
            duplicate_data.head(50),
            use_container_width=True
        )
else:
    st.info("No predefined business key is available for this dataset.")

# --------------------------------------------------
# 12. INVALID VALUE INVESTIGATION
# --------------------------------------------------

st.subheader("Invalid Value Investigation")

if invalid_details:
    invalid_report = pd.DataFrame(invalid_details)
    st.dataframe(
        invalid_report,
        use_container_width=True,
        hide_index=True
    )
else:
    st.success("No invalid values detected by the current validation rules.")

# --------------------------------------------------
# 13. CLEANING RECOMMENDATIONS
# --------------------------------------------------

st.subheader("Cleaning Recommendations")

recommendations = []

if unexpected_missing:
    recommendations.append(
        f"Investigate {unexpected_missing:,} unexpected missing values."
    )

if duplicate_rows:
    recommendations.append(
        f"Review {duplicate_rows:,} completely duplicated rows."
    )

if duplicate_key_count:
    recommendations.append(
        f"Check {duplicate_key_count:,} repeated business-key records."
    )

if invalid_values:
    recommendations.append(
        f"Review {invalid_values:,} values failing validation."
    )

if recommendations:
    for item in recommendations:
        st.warning(item)
else:
    st.success("No issues detected by the current checks.")

st.info(
    "Recommendations are advisory. Original data is not modified "
    "or deleted by this assessment."
)

# --------------------------------------------------
# 14. EXPORT QUALITY REPORT
# --------------------------------------------------

st.subheader("Download Quality Report")

report = quality.copy()
report_csv = report.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Column Quality Report",
    data=report_csv,
    file_name="signalsure_data_quality_report.csv",
    mime="text/csv"
)

# --------------------------------------------------
# 15. ORIGINAL DATA PREVIEW
# --------------------------------------------------

st.subheader("Original Dataset Preview")
st.dataframe(df.head(20), use_container_width=True)
