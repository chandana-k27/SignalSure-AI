
import streamlit as st
import pandas as pd

from utils.data_loader import get_available_datasets, load_dataset
from utils.databricks_connection import read_sql

st.title("🔍 Anomaly Detection")
st.caption("Identify unusual payment transactions using statistical analysis.")
st.divider()

# --------------------------------------------------
# 1. Select data source
# --------------------------------------------------
source = st.radio(
    "Select Data Source",
    ["CSV Dataset", "Databricks"],
    horizontal=True
)

try:
    if source == "Databricks":
        with st.spinner("Loading complete payment data from Databricks..."):
            payments = read_sql("""
                SELECT *
                FROM workspace.signalsure_ai.silver_order_payments
            """)

            gold_anomalies = read_sql("""
                SELECT *
                FROM workspace.signalsure_ai.gold_payment_anomalies
            """)

    else:
        available_files = get_available_datasets()
        payment_file = next(
            (
                f for f in available_files
                if f.lower() == "olist_order_payments_dataset.csv"
            ),
            None
        )

        if payment_file is None:
            st.error(
                "Payment CSV not found. Upload "
                "olist_order_payments_dataset.csv through Data Management."
            )
            st.stop()

        payments = load_dataset(payment_file)
        gold_anomalies = pd.DataFrame()

except Exception as e:
    st.error(f"Data loading failed: {e}")
    st.stop()

# --------------------------------------------------
# 2. Validate payment data
# --------------------------------------------------
if payments.empty:
    st.warning("No payment records found.")
    st.stop()

if "payment_value" not in payments.columns:
    st.error("The payment_value column is missing.")
    st.stop()

payments = payments.copy()
payments["payment_value"] = pd.to_numeric(
    payments["payment_value"], errors="coerce"
)

valid_payments = payments[
    payments["payment_value"].notna()
    & (payments["payment_value"] >= 0)
].copy()

if valid_payments.empty:
    st.warning("No valid payment values are available.")
    st.stop()

# --------------------------------------------------
# 3. IQR anomaly detection
# --------------------------------------------------
q1 = valid_payments["payment_value"].quantile(0.25)
q3 = valid_payments["payment_value"].quantile(0.75)
iqr = q3 - q1

lower_limit = max(0, q1 - 1.5 * iqr)
upper_limit = q3 + 1.5 * iqr

valid_payments["Detection Reason"] = "Normal"

valid_payments.loc[
    valid_payments["payment_value"] > upper_limit,
    "Detection Reason"
] = "Unusually High"

valid_payments.loc[
    valid_payments["payment_value"] < lower_limit,
    "Detection Reason"
] = "Unusually Low"

anomalies = valid_payments[
    valid_payments["Detection Reason"] != "Normal"
].copy()

normal_count = len(valid_payments) - len(anomalies)
unusual_count = len(anomalies)
unusual_percentage = unusual_count / len(valid_payments) * 100

# --------------------------------------------------
# 4. Overview
# --------------------------------------------------
st.subheader("Payment Anomaly Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Payments", f"{len(valid_payments):,}")
c2.metric("Normal Payments", f"{normal_count:,}")
c3.metric("Unusual Payments", f"{unusual_count:,}")
c4.metric("Unusual Rate", f"{unusual_percentage:.2f}%")

st.caption(
    f"Data source: {source} | "
    f"Records excluded due to missing or invalid payment values: "
    f"{len(payments) - len(valid_payments):,}"
)

st.divider()

# --------------------------------------------------
# 5. Detection method
# --------------------------------------------------
st.subheader("Detection Method – Interquartile Range (IQR)")

st.write(
    "The IQR method identifies payment values outside the "
    "statistical range calculated from the complete payment dataset."
)

m1, m2 = st.columns(2)
m1.metric("Lower Threshold", f"R$ {lower_limit:,.2f}")
m2.metric("Upper Threshold", f"R$ {upper_limit:,.2f}")

st.info(
    "Transactions outside these thresholds are flagged for review. "
    "A statistical anomaly is not proof of fraud."
)

# --------------------------------------------------
# 6. Normal vs unusual distribution
# --------------------------------------------------
st.subheader("Normal vs Unusual Transaction Distribution")

distribution = pd.DataFrame({
    "Transaction Type": ["Normal", "Unusual"],
    "Transactions": [normal_count, unusual_count]
})

st.bar_chart(
    distribution,
    x="Transaction Type",
    y="Transactions"
)

# --------------------------------------------------
# 7. Payment value distribution
# --------------------------------------------------
st.subheader("Payment Value Distribution")

histogram = valid_payments.copy()
histogram["Payment Range"] = pd.cut(
    histogram["payment_value"],
    bins=10,
    duplicates="drop"
).astype(str)

histogram_data = (
    histogram.groupby("Payment Range", observed=False)
    .size()
    .reset_index(name="Transactions")
)

st.bar_chart(
    histogram_data,
    x="Payment Range",
    y="Transactions"
)

# --------------------------------------------------
# 8. Unusual transactions by payment method
# --------------------------------------------------
st.subheader("Unusual Transactions by Payment Method")

if "payment_type" in anomalies.columns and not anomalies.empty:
    method_data = (
        anomalies.groupby("payment_type", dropna=False)
        .size()
        .reset_index(name="Unusual Transactions")
        .sort_values("Unusual Transactions", ascending=False)
    )

    st.bar_chart(
        method_data,
        x="payment_type",
        y="Unusual Transactions"
    )
else:
    st.info("Payment method breakdown is unavailable.")

# --------------------------------------------------
# 9. Flagged transaction records
# --------------------------------------------------
st.divider()
st.subheader("Flagged Payment Transactions")

if source == "Databricks":
    st.caption(
        "These records come from the existing Gold anomaly table. "
        "The distribution above is calculated independently from "
        "the complete Silver payment table using IQR."
    )

    flagged_records = gold_anomalies.copy()

    if flagged_records.empty:
        st.info("No flagged records were returned by the Gold anomaly table.")
    else:
        st.metric("Gold Flagged Records", f"{len(flagged_records):,}")
        st.dataframe(flagged_records, use_container_width=True)

else:
    flagged_records = anomalies.copy()

    if flagged_records.empty:
        st.success("No unusual payment transactions detected.")
    else:
        st.dataframe(flagged_records, use_container_width=True)

# --------------------------------------------------
# 10. Download report
# --------------------------------------------------
st.divider()
st.subheader("Download Anomaly Report")

if not flagged_records.empty:
    csv_data = flagged_records.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Anomaly Report (CSV)",
        data=csv_data,
        file_name="SignalSure_AI_Payment_Anomaly_Report.csv",
        mime="text/csv"
    )
else:
    st.caption("No flagged records are available to download.")
