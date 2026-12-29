
import streamlit as st
import pandas as pd
from utils.data_loader import get_available_datasets, load_dataset,load_gold_table

st.title("🔍 Anomaly Detection")
st.caption("Identify unusual payment transactions in e-commerce data.")
st.divider()
st.subheader("Databricks Anomaly Detection")

try:
    if st.button("Load Anomalies from Databricks"):
        gold_anomalies = load_gold_table("gold_payment_anomalies")

        if not gold_anomalies.empty:
            st.success("Anomaly data loaded from Databricks.")
            st.write(f"Total records: {len(gold_anomalies):,}")
            st.dataframe(gold_anomalies, width="stretch")
        else:
            st.warning("No anomaly records found in Databricks.")

except Exception as e:
    st.error(f"Databricks loading failed: {e}")
files = get_available_datasets()

if not files:
    st.warning("No datasets found. Upload CSV files first.")
    st.stop()

payment_file = "olist_order_payments_dataset.csv"

if payment_file not in files:
    st.warning("Olist payment dataset not found.")
    st.stop()

df = load_dataset(payment_file)

if "payment_value" not in df.columns:
    st.error("Payment value column not found.")
    st.stop()

# Calculate IQR limits
values = pd.to_numeric(df["payment_value"], errors="coerce").dropna()

q1 = values.quantile(0.25)
q3 = values.quantile(0.75)
iqr = q3 - q1

lower_limit = max(0, q1 - 1.5 * iqr)
upper_limit = q3 + 1.5 * iqr

# Identify unusual transactions
anomalies = df[
    (pd.to_numeric(df["payment_value"], errors="coerce") < lower_limit)
    | (pd.to_numeric(df["payment_value"], errors="coerce") > upper_limit)
].copy()

st.divider()
st.subheader("Payment Anomaly Overview")

a, b, c = st.columns(3)

a.metric("Total Transactions", f"{len(df):,}")
b.metric("Unusual Transactions", f"{len(anomalies):,}")
c.metric("Flagged Payment Value", f"R$ {anomalies['payment_value'].sum():,.2f}")

st.subheader("Detection Method")
st.write("Interquartile Range (IQR) statistical method")

st.write(f"Lower Limit: R$ {lower_limit:,.2f}")
st.write(f"Upper Limit: R$ {upper_limit:,.2f}")

st.info(
    "Transactions outside the calculated limits are flagged for review. "
    "An unusual transaction is not necessarily fraudulent."
)

st.subheader("Flagged Transactions")

st.subheader("Anomalies by Payment Method")

if not anomalies.empty:
    payment_analysis = (
        anomalies.groupby("payment_type")
        .size()
        .reset_index(name="Unusual Transactions")
        .sort_values("Unusual Transactions", ascending=False)
    )

    st.bar_chart(
        payment_analysis,
        x="payment_type",
        y="Unusual Transactions"
    )

    st.dataframe(payment_analysis, use_container_width=True)
else:
    st.info("No unusual transactions available for analysis.")


st.subheader("Transaction Distribution")

normal_count = len(df) - len(anomalies)

chart_data = pd.DataFrame({
    "Transaction Type": ["Normal", "Unusual"],
    "Count": [normal_count, len(anomalies)]
})

st.bar_chart(
    chart_data,
    x="Transaction Type",
    y="Count",
    color="Transaction Type"
)

st.caption(
    f"{len(anomalies) / max(len(df), 1) * 100:.2f}% "
    "of transactions were flagged for review."
)


if not anomalies.empty:
    anomalies["Detection Reason"] = anomalies["payment_value"].apply(
        lambda value: "Unusually High" if value > upper_limit
        else "Unusually Low"
    )

    st.dataframe(anomalies, use_container_width=True)

    st.download_button(
        "Download Anomaly Report",
        anomalies.to_csv(index=False).encode("utf-8"),
        file_name="payment_anomaly_report.csv",
        mime="text/csv"
    )
else:
    st.success("No unusual payment transactions detected.")
