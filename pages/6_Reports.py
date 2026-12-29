
import io
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
)

from utils.data_loader import (
    load_dataset,
    get_available_datasets,
    get_dataset_summary,
    load_gold_table
)


# =====================================================
# 1. PAGE CONFIGURATION AND SOURCE
# =====================================================

st.set_page_config(
    page_title="SignalSure AI - Reports",
    page_icon="📑",
    layout="wide"
)

st.title("📑 SignalSure AI – Reports & Insights")
st.caption("Professional business intelligence, data quality and anomaly reporting.")

st.info(
    "Reports use the selected source. Original raw CSV datasets "
    "are not modified."
)

previous_source = st.session_state.get(
    "signalsure_active_source", "Local CSV"
)

source = st.radio(
    "Select report data source",
    ["Local CSV", "Databricks"],
    index=1 if str(previous_source).lower() == "databricks" else 0,
    horizontal=True
)

st.session_state["signalsure_active_source"] = source

generated_at = datetime.now()


# =====================================================
# 2. COMMON HELPERS
# =====================================================

def money(value):
    try:
        value = float(value)
        if not np.isfinite(value):
            return "Not available"
        return f"R$ {value:,.2f}"
    except (TypeError, ValueError):
        return "Not available"


def number(value):
    try:
        return float(pd.to_numeric(value, errors="coerce"))
    except (TypeError, ValueError):
        return 0.0


def safe_percentage(numerator, denominator):
    if not denominator:
        return 0.0
    return round(float(numerator) / float(denominator) * 100, 2)


def dataframe_csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")


def first_existing(df, candidates):
    for column in candidates:
        if column in df.columns:
            return column
    return None


def download_csv(label, df, filename):
    if df is not None and not df.empty:
        st.download_button(
            label,
            dataframe_csv(df),
            file_name=filename,
            mime="text/csv"
        )


def load_gold_safely(table_name):
    try:
        result = load_gold_table(table_name)
        if result is None:
            return pd.DataFrame()
        return result
    except Exception as error:
        st.warning(f"Could not load {table_name}: {error}")
        return pd.DataFrame()


# =====================================================
# 3. LOAD DATA BASED ON SELECTED SOURCE
# =====================================================

orders = pd.DataFrame()
items = pd.DataFrame()
customers = pd.DataFrame()
payments = pd.DataFrame()

monthly_gold = pd.DataFrame()
state_gold = pd.DataFrame()
quality_gold = pd.DataFrame()
anomalies_gold = pd.DataFrame()
forecast_gold = pd.DataFrame()
predictions_gold = pd.DataFrame()
order_gold = pd.DataFrame()

available_files = []
dataset_frames = {}
load_notes = []

if source == "Local CSV":

    available_files = [
        f for f in get_available_datasets()
        if str(f).lower().endswith(".csv")
    ]

    if not available_files:
        st.error(
            "No local CSV datasets were found in data/raw. "
            "Upload the Olist CSV files through Data Management."
        )
        st.stop()

    def get_csv(file_name):
        if file_name not in available_files:
            return pd.DataFrame()

        try:
            return load_dataset(file_name)
        except Exception as error:
            load_notes.append(f"{file_name}: {error}")
            return pd.DataFrame()

    for file_name in available_files:
        dataset_frames[file_name] = get_csv(file_name)

    orders = dataset_frames.get(
        "olist_orders_dataset.csv", pd.DataFrame()
    )

    items = dataset_frames.get(
        "olist_order_items_dataset.csv", pd.DataFrame()
    )

    customers = dataset_frames.get(
        "olist_customers_dataset.csv", pd.DataFrame()
    )

    payments = dataset_frames.get(
        "olist_order_payments_dataset.csv", pd.DataFrame()
    )

else:

    st.subheader("Databricks Gold Data")

    gold_tables = {
        "Order Summary": "gold_order_summary",
        "Monthly Sales": "gold_monthly_sales",
        "State Performance": "gold_state_performance",
        "Payment Analysis": "gold_payment_analysis",
        "Data Quality": "gold_data_quality",
        "Payment Anomalies": "gold_payment_anomalies",
        "Forecast Metrics": "gold_forecast_metrics",
        "Weekly Predictions": "gold_weekly_predictions"
    }

    with st.spinner("Loading Databricks Gold tables..."):

        order_gold = load_gold_safely("gold_order_summary")
        monthly_gold = load_gold_safely("gold_monthly_sales")
        state_gold = load_gold_safely("gold_state_performance")
        payments = load_gold_safely("gold_payment_analysis")
        quality_gold = load_gold_safely("gold_data_quality")
        anomalies_gold = load_gold_safely("gold_payment_anomalies")
        forecast_gold = load_gold_safely("gold_forecast_metrics")
        predictions_gold = load_gold_safely("gold_weekly_predictions")

    table_status = pd.DataFrame([
        {
            "Gold Table": name,
            "Records": len(df),
            "Status": "Loaded" if not df.empty else "Empty / unavailable"
        }
        for name, df in [
            ("gold_order_summary", order_gold),
            ("gold_monthly_sales", monthly_gold),
            ("gold_state_performance", state_gold),
            ("gold_payment_analysis", payments),
            ("gold_data_quality", quality_gold),
            ("gold_payment_anomalies", anomalies_gold),
            ("gold_forecast_metrics", forecast_gold),
            ("gold_weekly_predictions", predictions_gold)
        ]
    ])

    st.dataframe(table_status, width="stretch", hide_index=True)

    if all(
        df.empty for df in [
            order_gold, monthly_gold, state_gold, payments,
            quality_gold, anomalies_gold, forecast_gold,
            predictions_gold
        ]
    ):
        st.error(
            "No Gold tables could be loaded. Check the Databricks "
            "connection and catalog/schema configuration."
        )
        st.stop()

    orders = order_gold


# =====================================================
# 4. BUSINESS ANALYTICS
# =====================================================

business_metrics = []
monthly_revenue = pd.DataFrame()
state_performance = pd.DataFrame()
business_notes = []

total_orders = None
delivered_orders = None
total_revenue = None
average_order_value = None

if source == "Local CSV":

    required_orders = {
        "order_id", "order_status", "order_purchase_timestamp"
    }

    if (
        not orders.empty
        and not items.empty
        and required_orders.issubset(orders.columns)
        and {"order_id", "price"}.issubset(items.columns)
    ):

        order_work = orders.copy()
        item_work = items.copy()

        order_work["order_status"] = (
            order_work["order_status"].astype(str).str.lower()
        )

        order_work["order_purchase_timestamp"] = pd.to_datetime(
            order_work["order_purchase_timestamp"],
            errors="coerce"
        )

        item_work["price"] = pd.to_numeric(
            item_work["price"], errors="coerce"
        )

        total_orders = int(order_work["order_id"].nunique())

        delivered = order_work[
            order_work["order_status"] == "delivered"
        ].copy()

        delivered_orders = int(delivered["order_id"].nunique())

        delivered_items = item_work[
            item_work["order_id"].isin(delivered["order_id"])
        ]

        total_revenue = float(
            delivered_items["price"].sum()
        )

        average_order_value = (
            total_revenue / delivered_orders
            if delivered_orders else 0
        )

        revenue_by_order = (
            delivered_items.groupby("order_id", as_index=False)["price"]
            .sum()
        )

        revenue_by_date = delivered[
            ["order_id", "order_purchase_timestamp"]
        ].dropna().merge(
            revenue_by_order,
            on="order_id",
            how="inner"
        )

        if not revenue_by_date.empty:
            revenue_by_date["month"] = (
                revenue_by_date["order_purchase_timestamp"]
                .dt.to_period("M").astype(str)
            )

            monthly_revenue = (
                revenue_by_date.groupby("month", as_index=False)["price"]
                .sum()
                .rename(columns={"price": "revenue"})
                .sort_values("month")
            )

        if (
            not customers.empty
            and {"customer_id", "customer_state"}.issubset(customers.columns)
        ):

            state_orders = delivered.merge(
                customers[["customer_id", "customer_state"]].drop_duplicates(
                    "customer_id"
                ),
                on="customer_id",
                how="left"
            )

            state_revenue = state_orders.merge(
                revenue_by_order,
                on="order_id",
                how="inner"
            )

            state_performance = (
                state_revenue.groupby("customer_state", as_index=False)
                .agg(
                    delivered_orders=("order_id", "nunique"),
                    revenue=("price", "sum")
                )
                .sort_values("revenue", ascending=False)
            )

    else:
        business_notes.append(
            "Business analysis requires orders and order-items CSV files "
            "with their expected columns."
        )

else:

    if not order_gold.empty:

        order_id_col = first_existing(
            order_gold, ["order_id", "Order_ID"]
        )

        status_col = first_existing(
            order_gold, ["order_status", "Order_Status"]
        )

        revenue_col = first_existing(
            order_gold, ["item_revenue", "total_revenue", "revenue"]
        )

        total_orders = (
            int(order_gold[order_id_col].nunique())
            if order_id_col else len(order_gold)
        )

        if status_col:
            delivered_mask = (
                order_gold[status_col].astype(str).str.lower() == "delivered"
            )
            delivered_orders = (
                int(order_gold.loc[delivered_mask, order_id_col].nunique())
                if order_id_col else int(delivered_mask.sum())
            )

            if revenue_col:
                total_revenue = number(
                    pd.to_numeric(
                        order_gold.loc[delivered_mask, revenue_col],
                        errors="coerce"
                    ).sum()
                )

        elif revenue_col:
            total_revenue = number(
                pd.to_numeric(order_gold[revenue_col], errors="coerce").sum()
            )

        if delivered_orders is None:
            delivered_orders = (
                int(order_gold[order_id_col].nunique())
                if order_id_col else len(order_gold)
            )

        if total_revenue is not None:
            average_order_value = (
                total_revenue / delivered_orders
                if delivered_orders else 0
            )

    if not monthly_gold.empty:

        month_col = first_existing(
            monthly_gold, ["purchase_month", "month", "Month"]
        )

        revenue_col = first_existing(
            monthly_gold, ["total_revenue", "revenue", "Revenue"]
        )

        if month_col and revenue_col:
            monthly_revenue = monthly_gold[
                [month_col, revenue_col]
            ].copy()

            monthly_revenue.columns = ["month", "revenue"]

            monthly_revenue["revenue"] = pd.to_numeric(
                monthly_revenue["revenue"], errors="coerce"
            ).fillna(0)

            monthly_revenue = monthly_revenue.sort_values("month")

    if not state_gold.empty:

        state_col = first_existing(
            state_gold, ["customer_state", "state", "State"]
        )

        revenue_col = first_existing(
            state_gold, ["total_revenue", "revenue", "Revenue"]
        )

        delivered_col = first_existing(
            state_gold, ["delivered_orders", "total_orders"]
        )

        if state_col and revenue_col:
            state_performance = state_gold.copy()

            rename = {
                state_col: "customer_state",
                revenue_col: "revenue"
            }

            if delivered_col:
                rename[delivered_col] = "delivered_orders"

            state_performance = state_performance.rename(columns=rename)

            if "delivered_orders" not in state_performance:
                state_performance["delivered_orders"] = np.nan

            state_performance["revenue"] = pd.to_numeric(
                state_performance["revenue"], errors="coerce"
            ).fillna(0)

            state_performance = state_performance.sort_values(
                "revenue", ascending=False
            )

    if monthly_revenue.empty:
        business_notes.append(
            "Monthly revenue chart unavailable: expected month and revenue "
            "columns were not found in gold_monthly_sales."
        )

    if state_performance.empty:
        business_notes.append(
            "State performance unavailable: expected state and revenue "
            "columns were not found in gold_state_performance."
        )

if total_orders is not None:
    business_metrics = [
        ["Metric", "Value"],
        ["Total unique orders", f"{total_orders:,}"],
        [
            "Delivered orders",
            f"{delivered_orders:,}" if delivered_orders is not None else "N/A"
        ],
        [
            "Delivered item-price revenue",
            money(total_revenue)
        ],
        [
            "Average order value",
            money(average_order_value)
        ],
        [
            "Delivery rate",
            (
                f"{safe_percentage(delivered_orders, total_orders)}%"
                if delivered_orders is not None else "N/A"
            )
        ]
    ]


# =====================================================
# 5. DATA QUALITY REPORT
# =====================================================

quality_rows = []
total_missing = 0
total_duplicates_business = 0
geolocation_duplicates = 0
dataset_count = 0

if source == "Local CSV":

    for file_name, df in dataset_frames.items():

        if df is None or df.empty:
            continue

        summary = get_dataset_summary(df)

        rows = int(summary["rows"])
        columns = int(summary["columns"])
        missing = int(summary["missing_values"])
        duplicates = int(summary["duplicate_rows"])

        missing_pct = (
            safe_percentage(missing, rows * columns)
            if rows and columns else 0
        )

        duplicate_pct = (
            safe_percentage(duplicates, rows)
            if rows else 0
        )

        quality_rows.append({
            "Dataset": file_name,
            "Rows": rows,
            "Columns": columns,
            "Missing Values": missing,
            "Missing Cells (%)": missing_pct,
            "Exact Duplicate Rows": duplicates,
            "Duplicate Rows (%)": duplicate_pct,
            "Memory (MB)": round(
                float(summary.get("memory_usage_mb", 0)), 2
            )
        })

        total_missing += missing

        if "geolocation" in file_name.lower():
            geolocation_duplicates += duplicates
        else:
            total_duplicates_business += duplicates

        dataset_count += 1

    quality_df = pd.DataFrame(quality_rows)

else:

    quality_df = pd.DataFrame()

    if not quality_gold.empty:

        dataset_col = first_existing(
            quality_gold, ["Dataset", "dataset", "table_name"]
        )

        rows_col = first_existing(
            quality_gold, ["Total_Rows", "total_rows", "Rows"]
        )

        missing_col = first_existing(
            quality_gold, ["Total_Missing", "total_missing", "Missing Values"]
        )

        duplicates_col = first_existing(
            quality_gold, ["Duplicate_Rows", "duplicate_rows", "Duplicates"]
        )

        trust_col = first_existing(
            quality_gold, ["Trust_Score", "trust_score"]
        )

        quality_df = quality_gold.copy()

        rename = {}
        if dataset_col:
            rename[dataset_col] = "Dataset"
        if rows_col:
            rename[rows_col] = "Rows"
        if missing_col:
            rename[missing_col] = "Missing Values"
        if duplicates_col:
            rename[duplicates_col] = "Exact Duplicate Rows"
        if trust_col:
            rename[trust_col] = "Trust Score"

        quality_df = quality_df.rename(columns=rename)

        if "Rows" in quality_df:
            total_rows = pd.to_numeric(
                quality_df["Rows"], errors="coerce"
            ).fillna(0)
            dataset_count = len(quality_df)

        if "Missing Values" in quality_df:
            total_missing = int(
                pd.to_numeric(
                    quality_df["Missing Values"], errors="coerce"
                ).fillna(0).sum()
            )

        if "Exact Duplicate Rows" in quality_df:
            total_duplicates_business = int(
                pd.to_numeric(
                    quality_df["Exact Duplicate Rows"], errors="coerce"
                ).fillna(0).sum()
            )

        quality_df["Source"] = "Databricks Gold"


# =====================================================
# 6. ANOMALY REPORT
# =====================================================

anomaly_df = pd.DataFrame()
anomaly_metrics = []
anomaly_notes = []

if source == "Local CSV":

    if (
        not payments.empty
        and "payment_value" in payments.columns
    ):

        payment_values = pd.to_numeric(
            payments["payment_value"], errors="coerce"
        ).dropna()

        payment_values = payment_values[payment_values >= 0]

        if not payment_values.empty:

            q1 = payment_values.quantile(0.25)
            q3 = payment_values.quantile(0.75)
            iqr = q3 - q1

            lower_limit = max(0, q1 - 1.5 * iqr)
            upper_limit = q3 + 1.5 * iqr

            flagged = payment_values[
                (payment_values < lower_limit)
                | (payment_values > upper_limit)
            ]

            anomaly_df = pd.DataFrame({
                "Metric": [
                    "Valid non-negative payment records",
                    "Unusual payment records",
                    "Unusual record percentage",
                    "Lower IQR limit",
                    "Upper IQR limit",
                    "Total flagged payment value"
                ],
                "Value": [
                    f"{len(payment_values):,}",
                    f"{len(flagged):,}",
                    f"{safe_percentage(len(flagged), len(payment_values))}%",
                    money(lower_limit),
                    money(upper_limit),
                    money(flagged.sum())
                ]
            })

            anomaly_metrics = [
                ["Metric", "Value"],
                ["Valid payment records", f"{len(payment_values):,}"],
                ["Unusual payment records", f"{len(flagged):,}"],
                [
                    "Unusual record percentage",
                    f"{safe_percentage(len(flagged), len(payment_values))}%"
                ],
                ["Lower IQR threshold", money(lower_limit)],
                ["Upper IQR threshold", money(upper_limit)],
                ["Total flagged payment value", money(flagged.sum())]
            ]

    else:
        anomaly_notes.append(
            "Payment CSV or payment_value column is unavailable."
        )

else:

    if not anomalies_gold.empty:

        anomaly_df = anomalies_gold.copy()

        value_col = first_existing(
            anomaly_df, ["payment_value", "Payment_Value"]
        )

        order_col = first_existing(
            anomaly_df, ["order_id", "Order_ID"]
        )

        anomaly_count = len(anomaly_df)

        flagged_value = (
            pd.to_numeric(
                anomaly_df[value_col], errors="coerce"
            ).fillna(0).sum()
            if value_col else 0
        )

        anomaly_metrics = [
            ["Metric", "Value"],
            ["Records returned by Gold anomaly table", f"{anomaly_count:,}"],
            [
                "Unique affected orders",
                (
                    f"{anomaly_df[order_col].nunique():,}"
                    if order_col else "Not available"
                )
            ],
            [
                "Total returned payment value",
                money(flagged_value)
            ]
        ]

        anomaly_notes.append(
            "Databricks anomaly results are read from gold_payment_anomalies. "
            "The returned rows are treated as precomputed anomaly results; "
            "the IQR thresholds are not recalculated from this table."
        )

    else:
        anomaly_notes.append(
            "gold_payment_anomalies is empty or unavailable."
        )


# =====================================================
# 7. PREDICTIVE ANALYTICS
# =====================================================

prediction_status = ""
prediction_scores = pd.DataFrame()
prediction_weekly = pd.Series(dtype=float)
prediction_best_model = None
prediction_best_backtest = pd.DataFrame()

if source == "Local CSV":

    def weekly_orders(df):

        data = df.copy()

        data["ts"] = pd.to_datetime(
            data["order_purchase_timestamp"], errors="coerce"
        )

        data = data.dropna(subset=["ts"])

        data = data[
            ~data["order_status"].astype(str).str.lower().isin(
                ["canceled", "unavailable"]
            )
        ]

        data = data[
            (data["ts"] >= "2017-01-01")
            & (
                data["ts"]
                < pd.Timestamp("2018-08-31") + pd.Timedelta(days=1)
            )
        ]

        weekly = (
            data.set_index("ts")
            .resample("W-SUN")["order_id"]
            .count()
        )

        return weekly.iloc[1:-1].rename("orders")

    def make_features(weekly, use_trend=True):

        features = pd.concat(
            {
                f"lag{k}": weekly.shift(k)
                for k in range(1, 5)
            },
            axis=1
        )

        if use_trend:
            features["trend"] = np.arange(len(weekly))

        return pd.concat(
            [weekly.rename("y"), features], axis=1
        ).dropna()

    def backtest(weekly, use_trend, predict_change):

        data = make_features(weekly, use_trend)

        n_test = 12

        if len(data) <= n_test:
            raise ValueError("Insufficient weekly history.")

        columns = [c for c in data.columns if c != "y"]
        rows = []

        for i in range(len(data) - n_test, len(data)):

            train = data.iloc[:i]
            test = data.iloc[[i]]

            target = (
                train["y"] - train["lag1"]
                if predict_change else train["y"]
            )

            model = make_pipeline(
                StandardScaler(),
                Ridge(alpha=1.0)
            )

            model.fit(train[columns], target)

            pred = float(model.predict(test[columns])[0])

            if predict_change:
                pred += float(test["lag1"].iloc[0])

            rows.append({
                "week_ending": test.index[0],
                "actual": float(test["y"].iloc[0]),
                "model": max(0, pred),
                "last_week": float(test["lag1"].iloc[0]),
                "avg_4_weeks": float(
                    test[[f"lag{k}" for k in range(1, 5)]]
                    .mean(axis=1).iloc[0]
                )
            })

        return pd.DataFrame(rows).set_index("week_ending")

    def score(actual, predicted):

        actual = pd.Series(actual, dtype=float)
        predicted = pd.Series(predicted, dtype=float)

        mae = (actual - predicted).abs().mean()

        valid = actual != 0

        mape = (
            (
                (actual[valid] - predicted[valid]).abs()
                / actual[valid]
            ).mean() * 100
            if valid.any() else np.nan
        )

        return mae, mape

    if (
        not orders.empty
        and {
            "order_purchase_timestamp",
            "order_status",
            "order_id"
        }.issubset(orders.columns)
    ):

        try:

            prediction_weekly = weekly_orders(orders)

            if len(prediction_weekly) >= 30:

                variants = {
                    "Ridge + trend": (True, False),
                    "Ridge, no trend": (False, False),
                    "Ridge, no trend, predict change": (False, True)
                }

                results = {
                    name: backtest(prediction_weekly, trend, change)
                    for name, (trend, change) in variants.items()
                }

                base = next(iter(results.values()))

                score_rows = {
                    name: score(df["actual"], df["model"])
                    for name, df in results.items()
                }

                score_rows["Same as last week"] = score(
                    base["actual"], base["last_week"]
                )

                score_rows["4-week average"] = score(
                    base["actual"], base["avg_4_weeks"]
                )

                prediction_scores = pd.DataFrame(
                    score_rows,
                    index=["MAE (orders)", "MAPE (%)"]
                ).T.round(2)

                prediction_best_model = prediction_scores.loc[
                    list(variants), "MAE (orders)"
                ].idxmin()

                prediction_best_backtest = results[
                    prediction_best_model
                ]

                prediction_status = (
                    "Forecast evaluation completed using 12-week "
                    "walk-forward testing on historical Olist data."
                )

            else:
                prediction_status = (
                    "Insufficient complete weekly history. "
                    "At least 30 weeks are required."
                )

        except Exception as error:
            prediction_status = (
                f"Forecast evaluation could not be completed: {error}"
            )

    else:
        prediction_status = (
            "Forecast evaluation unavailable: required order columns missing."
        )

else:

    prediction_status = (
        "Forecast results are loaded directly from Databricks Gold tables."
    )

    if not forecast_gold.empty:
        prediction_scores = forecast_gold.copy()

    if not predictions_gold.empty:
        prediction_best_backtest = predictions_gold.copy()


# =====================================================
# 8. EXECUTIVE SUMMARY
# =====================================================

st.divider()
st.header("1. Executive Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Datasets Analysed", f"{dataset_count:,}")
c2.metric("Total Missing Values", f"{total_missing:,}")
c3.metric(
    "Duplicate Rows",
    f"{total_duplicates_business:,}"
)
c4.metric(
    "Total Orders",
    f"{total_orders:,}" if total_orders is not None else "N/A"
)

if total_revenue is not None:
    st.subheader("Business Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Delivered Orders",
        f"{delivered_orders:,}"
    )

    c2.metric(
        "Item-price Revenue",
        money(total_revenue)
    )

    c3.metric(
        "Average Order Value",
        money(average_order_value)
    )

    if source == "Local CSV":
        st.caption(
            "Revenue is calculated from delivered order-item prices only. "
            "It excludes freight, discounts and other payment adjustments."
        )

elif source == "Databricks":
    st.info(
        "Business totals are shown when the required order summary "
        "columns are available in gold_order_summary."
    )

for note in business_notes:
    st.warning(note)


# =====================================================
# 9. BUSINESS ANALYTICS REPORT
# =====================================================

st.divider()
st.header("2. Business Analytics Report")

if not monthly_revenue.empty:

    st.subheader("Monthly Revenue Trend")

    st.line_chart(
        monthly_revenue.set_index("month")["revenue"]
    )

    st.dataframe(
        monthly_revenue,
        width="stretch",
        hide_index=True
    )

    download_csv(
        "Download Monthly Revenue CSV",
        monthly_revenue,
        "SignalSure_Monthly_Revenue.csv"
    )

if not state_performance.empty:

    st.subheader("Top 10 States by Revenue")

    st.bar_chart(
        state_performance.head(10).set_index("customer_state")["revenue"],
        horizontal=True
    )

    st.dataframe(
        state_performance,
        width="stretch",
        hide_index=True
    )

    download_csv(
        "Download State Performance CSV",
        state_performance,
        "SignalSure_State_Performance.csv"
    )

if source == "Databricks" and not payments.empty:

    st.subheader("Payment Analysis")

    st.dataframe(
        payments,
        width="stretch",
        hide_index=True
    )

    download_csv(
        "Download Payment Analysis CSV",
        payments,
        "SignalSure_Payment_Analysis.csv"
    )


# =====================================================
# 10. DATA QUALITY REPORT
# =====================================================

st.divider()
st.header("3. Data Quality Report")

if not quality_df.empty:

    st.dataframe(
        quality_df,
        width="stretch",
        hide_index=True
    )

    download_csv(
        "Download Data Quality CSV",
        quality_df,
        "SignalSure_Data_Quality.csv"
    )

    if source == "Local CSV":
        st.caption(
            "Missing Cells (%) is missing cells divided by total cells. "
            "Duplicate Rows (%) is exact duplicate rows divided by total rows. "
            "These diagnostic percentages are not the Data Trust Score."
        )
    else:
        st.caption(
            "Databricks quality figures are read from gold_data_quality. "
            "Trust scores are displayed when provided by the Gold table."
        )

else:
    st.warning("No data quality results are available for this source.")


# =====================================================
# 11. ANOMALY DETECTION REPORT
# =====================================================

st.divider()
st.header("4. Anomaly Detection Report")

if not anomaly_df.empty:

    st.dataframe(
        anomaly_df,
        width="stretch",
        hide_index=True
    )

    download_csv(
        "Download Anomaly Report CSV",
        anomaly_df,
        "SignalSure_Anomaly_Report.csv"
    )

for note in anomaly_notes:
    st.info(note)

if source == "Local CSV":
    st.caption(
        "The IQR method identifies statistical outliers. "
        "An unusual payment is not confirmed fraud."
    )


# =====================================================
# 12. PREDICTIVE ANALYTICS REPORT
# =====================================================

st.divider()
st.header("5. Predictive Analytics Report")

st.info(prediction_status)

if not prediction_scores.empty:

    st.subheader("Forecast Model Performance")

    st.dataframe(
        prediction_scores,
        width="stretch",
        hide_index=True
    )

    download_csv(
        "Download Forecast Metrics CSV",
        prediction_scores.reset_index(names="Model"),
        "SignalSure_Forecast_Metrics.csv"
    )

if not prediction_best_backtest.empty:

    st.subheader("Weekly Predictions")

    st.dataframe(
        prediction_best_backtest,
        width="stretch",
        hide_index=True
    )

    download_csv(
        "Download Weekly Predictions CSV",
        prediction_best_backtest.reset_index(),
        "SignalSure_Weekly_Predictions.csv"
    )

if source == "Local CSV" and prediction_best_model:
    st.caption(
        f"Best Ridge variant by MAE on the test weeks: "
        f"{prediction_best_model}. This is a descriptive comparison, "
        "not an independent final holdout estimate."
    )


# =====================================================
# 13. EXECUTIVE SUMMARY CSV
# =====================================================

st.divider()
st.header("6. Download Reports")

summary_df = pd.DataFrame([
    ["Report Generated", generated_at.strftime("%d-%m-%Y %H:%M")],
    ["Data Source", source],
    ["Datasets Analysed", dataset_count],
    ["Total Missing Values", total_missing],
    ["Duplicate Rows", total_duplicates_business],
    [
        "Total Unique Orders",
        total_orders if total_orders is not None else "Not available"
    ],
    [
        "Delivered Orders",
        delivered_orders if delivered_orders is not None else "Not available"
    ],
    [
        "Delivered Item-price Revenue",
        money(total_revenue)
    ],
    [
        "Average Order Value",
        money(average_order_value)
    ]
], columns=["Report Metric", "Value"])

st.dataframe(
    summary_df,
    width="stretch",
    hide_index=True
)

download_csv(
    "Download Executive Summary CSV",
    summary_df,
    "SignalSure_Executive_Summary.csv"
)


# =====================================================
# 14. PROFESSIONAL PDF REPORT
# =====================================================

def generate_pdf_report():

    buffer = io.BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=19 * mm,
        bottomMargin=20 * mm,
        title="SignalSure AI - Business Intelligence and Data Trust Report",
        author="SignalSure AI"
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "SignalTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=22,
        leading=27,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=8
    )

    subtitle_style = ParagraphStyle(
        "SignalSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#526477"),
        spaceAfter=7
    )

    section_style = ParagraphStyle(
        "SignalSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=7
    )

    body_style = ParagraphStyle(
        "SignalBody",
        parent=styles["BodyText"],
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#263445"),
        spaceAfter=6
    )

    note_style = ParagraphStyle(
        "SignalNote",
        parent=body_style,
        fontSize=7.5,
        leading=10
    )

    elements = []

    def add_table(data, widths=None):

        table = Table(
            data,
            colWidths=widths,
            repeatRows=1,
            hAlign="LEFT"
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D9E2F3")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                colors.white,
                colors.HexColor("#F2F6FA")
            ]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
        ]))

        elements.append(table)
        elements.append(Spacer(1, 8))

    def add_footer(canvas, doc):

        canvas.saveState()

        page_width, _ = A4

        canvas.setStrokeColor(colors.HexColor("#D9E2F3"))
        canvas.line(
            17 * mm, 14 * mm,
            page_width - 17 * mm, 14 * mm
        )

        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#64748B"))

        canvas.drawString(
            17 * mm, 9 * mm,
            "SignalSure AI | E-Commerce Data Trust & Analytics"
        )

        canvas.drawRightString(
            page_width - 17 * mm, 9 * mm,
            f"Page {doc.page}"
        )

        canvas.restoreState()

    # Cover
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("SIGNALSURE AI", title_style))

    elements.append(Paragraph(
        "E-Commerce Business Intelligence &amp; Data Trust Report",
        subtitle_style
    ))

    elements.append(Paragraph(
        f"Generated: {generated_at.strftime('%d %B %Y, %I:%M %p')}",
        subtitle_style
    ))

    elements.append(Paragraph(
        f"Data Source: {source}",
        subtitle_style
    ))

    # Executive summary
    elements.append(Paragraph("1. Executive Summary", section_style))

    elements.append(Paragraph(
        "This report consolidates business performance, data quality, "
        "payment anomaly and predictive analytics findings from the "
        "selected SignalSure AI data source.",
        body_style
    ))

    summary_table = [
        ["Report Metric", "Value"]
    ] + summary_df.values.tolist()

    add_table(elements, summary_table, [83 * mm, 87 * mm])

    # Business analytics
    elements.append(Paragraph("2. Business Analytics", section_style))

    if business_metrics:
        add_table(elements, business_metrics, [83 * mm, 87 * mm])
    else:
        elements.append(Paragraph(
            "Business metrics were unavailable from the selected source "
            "or the required columns were not found.",
            body_style
        ))

    if not monthly_revenue.empty:

        elements.append(Paragraph(
            "Monthly Revenue Trend",
            styles["Heading3"]
        ))

        monthly_table = [["Month", "Revenue"]]

        for _, row in monthly_revenue.iterrows():
            monthly_table.append([
                str(row["month"]),
                money(row["revenue"])
            ])

        add_table(elements, monthly_table, [83 * mm, 87 * mm])

    if not state_performance.empty:

        elements.append(Paragraph(
            "State Performance",
            styles["Heading3"]
        ))

        state_table = [
            ["State", "Delivered Orders", "Revenue"]
        ]

        for _, row in state_performance.head(10).iterrows():
            state_table.append([
                str(row["customer_state"]),
                (
                    f"{int(row['delivered_orders']):,}"
                    if pd.notna(row["delivered_orders"]) else "N/A"
                ),
                money(row["revenue"])
            ])

        add_table(
            elements,
            state_table,
            [45 * mm, 55 * mm, 70 * mm]
        )

    # Data quality
    elements.append(Paragraph(
        "3. Data Quality Assessment",
        section_style
    ))

    if not quality_df.empty:

        quality_export = quality_df.copy().fillna("N/A")

        quality_table = [
            [str(c) for c in quality_export.columns]
        ]

        for row in quality_export.head(30).values.tolist():
            quality_table.append([
                str(value)[:45] for value in row
            ])

        add_table(elements, quality_table)

    else:
        elements.append(Paragraph(
            "No data quality information was available.",
            body_style
        ))

    # Anomaly detection
    elements.append(Paragraph(
        "4. Anomaly Detection",
        section_style
    ))

    if anomaly_metrics:
        add_table(elements, anomaly_metrics, [83 * mm, 87 * mm])

    else:
        elements.append(Paragraph(
            "Anomaly analysis was unavailable for this data source.",
            body_style
        ))

    elements.append(Paragraph(
        "Statistical outliers are not confirmed fraud. "
        "They require further investigation.",
        note_style
    ))

    # Predictive analytics
    elements.append(Paragraph(
        "5. Predictive Analytics",
        section_style
    ))

    elements.append(Paragraph(
        prediction_status,
        body_style
    ))

    if not prediction_scores.empty:

        score_table = [
            ["Model / Metric"] +
            [str(c) for c in prediction_scores.columns]
        ]

        for index, row in prediction_scores.iterrows():
            score_table.append(
                [str(index)] +
                [
                    (
                        f"{value:.2f}"
                        if isinstance(value, (int, float, np.number))
                        and pd.notna(value)
                        else str(value)
                    )
                    for value in row.values
                ]
            )

        add_table(elements, score_table)

    if not prediction_best_backtest.empty:

        pred_table = [
            [str(c) for c in prediction_best_backtest.columns]
        ]

        for row in prediction_best_backtest.head(30).values.tolist():
            pred_table.append([
                (
                    f"{value:.2f}"
                    if isinstance(value, (int, float, np.number))
                    else str(value)
                )
                for value in row
            ])

        add_table(elements, pred_table)

    # Methodology
    elements.append(Paragraph(
        "6. Methodology &amp; Limitations",
        section_style
    ))

    elements.append(Paragraph(
        "Local CSV business revenue is calculated from delivered order-item "
        "prices. Databricks reports use the available Gold tables and their "
        "precomputed results. Data quality and anomaly results are reported "
        "from the selected source. Forecast evaluation uses historical Olist "
        "data where local order-level records are available. Databricks "
        "forecast results are read from the Gold forecast tables. Statistical "
        "payment outliers are not proof of fraud. The reporting page does "
        "not modify original raw datasets or write to Databricks tables.",
        body_style
    ))

    document.build(
        elements,
        onFirstPage=add_footer,
        onLaterPages=add_footer
    )

    buffer.seek(0)
    return buffer.getvalue()


# =====================================================
# 15. PDF DOWNLOAD
# =====================================================

st.divider()
st.subheader("Professional PDF Report")

if st.button(
    "Generate Professional PDF Report",
    type="primary"
):

    try:

        with st.spinner("Generating PDF report..."):

            pdf_bytes = generate_pdf_report()

        st.success("PDF report generated successfully.")

        st.download_button(
            "📥 Download SignalSure AI PDF Report",
            data=pdf_bytes,
            file_name=(
                "SignalSure_AI_Report_"
                + datetime.now().strftime("%Y%m%d_%H%M")
                + ".pdf"
            ),
            mime="application/pdf"
        )

    except Exception as error:
        st.error(f"PDF generation failed: {error}")


# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

st.caption(
    f"SignalSure AI | Automated Reporting Module | Source: {source}"
)
