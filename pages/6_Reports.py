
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
from reportlab.graphics.shapes import Drawing, Line, String
from reportlab.graphics.charts.linecharts import HorizontalLineChart
from reportlab.platypus import KeepTogether
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)

from utils.data_loader import (
    load_dataset,
    get_available_datasets,
    get_dataset_summary,
    load_gold_table,
    get_available_gold_tables
)


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SignalSure AI - Reports",
    page_icon="📑",
    layout="wide"
)

st.title("📑 SignalSure AI – Reports & Insights")
st.divider()
st.subheader("Databricks Consolidated Report")

if st.button("Load Consolidated Report from Databricks"):
    try:
        report_tables = {
            "Order Summary": "gold_order_summary",
            "Monthly Sales": "gold_monthly_sales",
            "Category Performance": "gold_category_performance",
            "State Performance": "gold_state_performance",
            "Payment Analysis": "gold_payment_analysis",
            "Data Quality": "gold_data_quality",
            "Payment Anomalies": "gold_payment_anomalies",
            "Forecast Metrics": "gold_forecast_metrics",
            "Weekly Predictions": "gold_weekly_predictions"
        }

        for report_name, table_name in report_tables.items():
            st.write(f"**{report_name}**")
            report_df = load_gold_table(table_name)
            st.dataframe(report_df, width="stretch")

        st.success("Consolidated report data loaded from Databricks.")

    except Exception as e:
        st.error(f"Databricks report loading failed: {e}")
st.caption(
    "Professional business intelligence, data quality "
    "and anomaly reporting."
)

st.info(
    "Reports are generated from the available Olist datasets. "
    "Original raw datasets are not modified."
)


# =====================================================
# DATA LOADING
# =====================================================

@st.cache_data(show_spinner=False)
def load_report_dataset(file_name):
    return load_dataset(file_name)


available_files = get_available_datasets()

if not available_files:
    st.error(
        "No CSV datasets found in data/raw. "
        "Please upload your Olist datasets through Data Management."
    )
    st.stop()


def get_data(file_name):
    """Load a dataset safely and return None if unavailable."""
    if file_name not in available_files:
        return None

    try:
        return load_report_dataset(file_name)
    except Exception as error:
        st.warning(f"Could not load {file_name}: {error}")
        return None


orders = get_data("olist_orders_dataset.csv")
items = get_data("olist_order_items_dataset.csv")
customers = get_data("olist_customers_dataset.csv")
payments = get_data("olist_order_payments_dataset.csv")


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def money(value):
    if pd.isna(value):
        return "Not available"
    return f"R$ {value:,.2f}"


def safe_percentage(numerator, denominator):
    if denominator == 0:
        return 0.0
    return round((numerator / denominator) * 100, 2)


def dataframe_csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")


def add_pdf_table(elements, data, widths=None):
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
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D9E2F3")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
            colors.white,
            colors.HexColor("#F2F6FA")
        ]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))

    elements.append(table)
    elements.append(Spacer(1, 10))


# =====================================================
# BUSINESS ANALYTICS
# =====================================================

business_metrics = []
monthly_revenue = pd.DataFrame()
state_performance = pd.DataFrame()
business_notes = []

total_orders = None
delivered_orders = None
total_revenue = None
average_order_value = None

if orders is not None and items is not None:

    required_order_columns = {
        "order_id",
        "order_status",
        "order_purchase_timestamp"
    }

    required_item_columns = {"order_id", "price"}

    if (
        required_order_columns.issubset(orders.columns)
        and required_item_columns.issubset(items.columns)
    ):

        orders_work = orders.copy()
        items_work = items.copy()

        orders_work["order_purchase_timestamp"] = pd.to_datetime(
            orders_work["order_purchase_timestamp"],
            errors="coerce"
        )

        items_work["price"] = pd.to_numeric(
            items_work["price"],
            errors="coerce"
        )

        total_orders = int(orders_work["order_id"].nunique())

        delivered = orders_work[
            orders_work["order_status"].astype(str).str.lower()
            == "delivered"
        ].copy()

        delivered_orders = int(delivered["order_id"].nunique())

        delivered_items = items_work[
            items_work["order_id"].isin(delivered["order_id"])
        ].copy()

        total_revenue = float(
            delivered_items["price"].sum(min_count=1)
        ) if delivered_items["price"].notna().any() else 0.0

        average_order_value = (
            total_revenue / delivered_orders
            if delivered_orders > 0 else 0.0
        )

        business_metrics = [
            ["Metric", "Value"],
            ["Total unique orders", f"{total_orders:,}"],
            ["Delivered unique orders", f"{delivered_orders:,}"],
            ["Delivered item-price revenue", money(total_revenue)],
            ["Average revenue per delivered order", money(average_order_value)],
            [
                "Delivery rate",
                f"{safe_percentage(delivered_orders, total_orders)}%"
            ]
        ]

        revenue_by_order = (
            delivered_items.groupby("order_id", as_index=False)["price"]
            .sum()
        )

        delivered_dates = delivered[
            ["order_id", "order_purchase_timestamp"]
        ].dropna()

        revenue_by_date = delivered_dates.merge(
            revenue_by_order,
            on="order_id",
            how="inner"
        )

        if not revenue_by_date.empty:
            revenue_by_date["month"] = (
                revenue_by_date["order_purchase_timestamp"]
                .dt.to_period("M")
                .astype(str)
            )

            monthly_revenue = (
                revenue_by_date.groupby("month", as_index=False)["price"]
                .sum()
                .rename(columns={"price": "revenue"})
            )

        if customers is not None and {
            "customer_id",
            "customer_state"
        }.issubset(customers.columns):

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
            "Business analysis skipped: required columns were missing."
        )

else:
    business_notes.append(
        "Business analysis unavailable: orders or order-items dataset missing."
    )


# =====================================================
# DATA QUALITY ANALYSIS
# =====================================================

quality_rows = []
total_missing = 0
total_duplicates_all = 0
total_duplicates_business = 0
geolocation_duplicates = 0
dataset_count = 0

for file_name in available_files:
    df = get_data(file_name)
    if df is None:
        continue

    summary = get_dataset_summary(df)
    rows = int(summary["rows"])
    missing = int(summary["missing_values"])
    duplicates = int(summary["duplicate_rows"])
    missing_pct = safe_percentage(missing, rows * int(summary["columns"])) if rows else 0.0
    duplicate_pct = safe_percentage(duplicates, rows) if rows else 0.0

    quality_rows.append({
        "Dataset": file_name,
        "Rows": rows,
        "Columns": int(summary["columns"]),
        "Missing Values": missing,
        "Missing Cells (%)": missing_pct,
        "Exact Duplicate Rows": duplicates,
        "Duplicate Rows (%)": duplicate_pct,
        "Memory (MB)": round(float(summary["memory_usage_mb"]), 2)
    })

    total_missing += missing
    total_duplicates_all += duplicates
    if file_name == "olist_geolocation_dataset.csv":
        geolocation_duplicates += duplicates
    else:
        total_duplicates_business += duplicates
    dataset_count += 1

quality_df = pd.DataFrame(quality_rows)

# =====================================================
# ANOMALY ANALYSIS
# =====================================================

anomaly_df = pd.DataFrame()
anomaly_metrics = []
anomaly_notes = []

if payments is not None and "payment_value" in payments.columns:

    payment_values = pd.to_numeric(
        payments["payment_value"],
        errors="coerce"
    ).dropna()

    payment_values = payment_values[
        payment_values >= 0
    ]

    if not payment_values.empty:

        q1 = payment_values.quantile(0.25)
        q3 = payment_values.quantile(0.75)
        iqr = q3 - q1

        lower_limit = max(0, q1 - (1.5 * iqr))
        upper_limit = q3 + (1.5 * iqr)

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
                len(payment_values),
                len(flagged),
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

        anomaly_notes.append(
            "Unusual payments are statistical outliers identified "
            "using the IQR method. They are not confirmed fraud."
        )

else:
    anomaly_notes.append(
        "Anomaly analysis unavailable: payment dataset or payment_value column missing."
    )


# =====================================================
# PREDICTIVE ANALYTICS (REPRODUCES THE EXISTING PREDICTION PAGE)
# =====================================================

PRED_START, PRED_END = "2017-01-01", "2018-08-31"
PRED_LAGS = 4
PRED_VARIANTS = {
    "Ridge + trend": dict(use_trend=True, predict_change=False),
    "Ridge, no trend": dict(use_trend=False, predict_change=False),
    "Ridge, no trend, predict change": dict(use_trend=False, predict_change=True),
}


def report_weekly_orders(source_orders, start=PRED_START, end=PRED_END):
    d = source_orders.copy()
    d["ts"] = pd.to_datetime(d["order_purchase_timestamp"], errors="coerce")
    d = d.dropna(subset=["ts"])
    d = d[~d["order_status"].isin(["canceled", "unavailable"])]
    d = d[(d.ts >= start) & (d.ts <= pd.Timestamp(end) + pd.Timedelta(days=1))]
    weekly = d.set_index("ts").resample("W-SUN")["order_id"].count()
    return weekly.iloc[1:-1].rename("orders")


def report_make_features(weekly, lags=PRED_LAGS, use_trend=True):
    features = pd.concat(
        {f"lag{k}": weekly.shift(k) for k in range(1, lags + 1)}, axis=1
    )
    if use_trend:
        features["trend"] = np.arange(len(weekly))
    return pd.concat([weekly.rename("y"), features], axis=1).dropna()


def report_backtest(weekly, n_test=12, lags=PRED_LAGS,
                    use_trend=True, predict_change=False):
    df = report_make_features(weekly, lags, use_trend)
    cols = [c for c in df.columns if c != "y"]
    lag_cols = [f"lag{k}" for k in range(1, lags + 1)]
    rows = []
    for i in range(len(df) - n_test, len(df)):
        train, test = df.iloc[:i], df.iloc[[i]]
        target = train.y - train.lag1 if predict_change else train.y
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(train[cols], target)
        pred = float(model.predict(test[cols])[0])
        if predict_change:
            pred += float(test.lag1.iloc[0])
        rows.append({
            "week_ending": test.index[0],
            "actual": float(test.y.iloc[0]),
            "model": max(0.0, pred),
            "last_week": float(test.lag1.iloc[0]),
            "avg_4_weeks": float(test[lag_cols].mean(axis=1).iloc[0]),
        })
    return pd.DataFrame(rows).set_index("week_ending")


def report_score(actual, predicted):
    error = (actual - predicted).abs()
    return error.mean(), (error / actual).mean() * 100


prediction_error = None
prediction_weekly = pd.Series(dtype=float)
prediction_results = {}
prediction_scores = pd.DataFrame()
prediction_best_model = None
prediction_best_backtest = pd.DataFrame()
prediction_status = "Forecast evaluation is unavailable. Check the orders dataset and required columns."

if orders is not None and {"order_purchase_timestamp", "order_status", "order_id"}.issubset(orders.columns):
    try:
        prediction_weekly = report_weekly_orders(orders)
        if len(prediction_weekly) >= 30:
            prediction_n_test = 12
            prediction_results = {
                name: report_backtest(prediction_weekly, prediction_n_test, **kwargs)
                for name, kwargs in PRED_VARIANTS.items()
            }
            baseline = next(iter(prediction_results.values()))
            score_rows = {
                name: report_score(bt.actual, bt.model)
                for name, bt in prediction_results.items()
            }
            score_rows["Same as last week"] = report_score(baseline.actual, baseline.last_week)
            score_rows["4-week average"] = report_score(baseline.actual, baseline.avg_4_weeks)
            prediction_scores = pd.DataFrame(
                score_rows, index=["MAE (orders)", "MAPE (%)"]
            ).T.round(1)
            prediction_best_model = prediction_scores.loc[list(PRED_VARIANTS), "MAE (orders)"].idxmin()
            prediction_best_backtest = prediction_results[prediction_best_model]
            prediction_status = "Forecast evaluation completed using the same Ridge variants and walk-forward backtesting logic as the Prediction page."
        else:
            prediction_status = "Insufficient complete weekly history for the forecasting evaluation (at least 30 weeks required)."
    except Exception as error:
        prediction_error = str(error)
        prediction_status = f"Forecast evaluation could not be completed: {prediction_error}"
else:
    prediction_status = "Forecast evaluation unavailable: required order columns are missing."

# =====================================================
# REPORT OVERVIEW
# =====================================================

st.header("1. Executive Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Datasets Available",
    f"{dataset_count:,}"
)

col2.metric(
    "Total Missing Values",
    f"{total_missing:,}"
)

col3.metric(
    "Duplicate Rows (excl. geolocation)",
    f"{total_duplicates_business:,}"
)

col4.metric(
    "Total Orders",
    f"{total_orders:,}" if total_orders is not None else "N/A"
)

st.caption(
    f"Data-quality scan: {total_missing:,} missing cells across all available datasets. "
    f"The geolocation file contains {geolocation_duplicates:,} exact repeated rows; "
    "these may represent repeated coordinates and are reported separately, not automatically treated as business-record errors."
)

if total_revenue is not None:
    st.subheader("Business Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric("Delivered Orders", f"{delivered_orders:,}")
    c2.metric("Item-price Revenue", money(total_revenue))
    c3.metric("Average Order Value", money(average_order_value))

    st.caption(
        "Revenue is calculated from delivered order-item prices only. "
        "It excludes freight charges, discounts and other payment adjustments."
    )

else:
    st.warning("Business metrics could not be calculated from the available datasets.")


# =====================================================
# BUSINESS REPORT
# =====================================================

st.divider()
st.header("2. Business Analytics Report")

if not monthly_revenue.empty:

    st.subheader("Monthly Revenue Trend")

    st.line_chart(
        monthly_revenue.set_index("month")["revenue"]
    )

    with st.expander("View monthly revenue data"):
        st.dataframe(monthly_revenue, use_container_width=True)

    st.download_button(
        "Download Monthly Revenue CSV",
        dataframe_csv(monthly_revenue),
        file_name="SignalSure_Monthly_Revenue.csv",
        mime="text/csv"
    )

if not state_performance.empty:

    st.subheader("Top 10 States by Delivered Item-price Revenue")
    top_states = state_performance.head(10).copy()
    st.bar_chart(
        top_states.set_index("customer_state")["revenue"],
        horizontal=True
    )
    st.caption("The chart shows the ten highest-revenue states. The table below retains all available states.")
    st.dataframe(
        state_performance,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download State Performance CSV",
        dataframe_csv(state_performance),
        file_name="SignalSure_State_Performance.csv",
        mime="text/csv"
    )

for note in business_notes:
    st.warning(note)


# =====================================================
# DATA QUALITY REPORT
# =====================================================

st.divider()
st.header("3. Data Quality Report")

if not quality_df.empty:

    st.dataframe(
        quality_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Data Quality CSV",
        dataframe_csv(quality_df),
        file_name="SignalSure_Data_Quality.csv",
        mime="text/csv"
    )

    st.caption(
        "Missing Cells (%) = missing cells divided by total cells in that dataset. "
        "Duplicate Rows (%) = exact duplicated rows divided by total rows. "
        "Repeated geolocation records may be legitimate coordinate repetitions. "
        "These diagnostic percentages are not the Data Trust Score calculated in the Data Quality module."
    )

else:
    st.warning("No datasets could be analysed.")


# =====================================================
# ANOMALY REPORT
# =====================================================

st.divider()
st.header("4. Anomaly Detection Report")

if not anomaly_df.empty:

    st.dataframe(
        anomaly_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Anomaly Summary CSV",
        dataframe_csv(anomaly_df),
        file_name="SignalSure_Anomaly_Report.csv",
        mime="text/csv"
    )

for note in anomaly_notes:
    st.info(note)


# =====================================================
# PREDICTION REPORT
# =====================================================

st.divider()
st.header("5. Predictive Analytics Report")

st.info(prediction_status)

if not prediction_scores.empty:
    p1, p2, p3 = st.columns(3)
    p1.metric("Historical Weeks", f"{len(prediction_weekly):,}")
    p2.metric("Test Weeks", "12")
    p3.metric("Best Ridge Variant (lowest MAE)", prediction_best_model)

    st.subheader("Model Performance Comparison")
    st.dataframe(prediction_scores, use_container_width=True)
    st.caption(
        "MAE is the average absolute error in orders. MAPE is the average absolute percentage error. "
        "The lowest-MAE variant is selected from these test weeks; this is a descriptive comparison, "
        "not an independent final holdout estimate."
    )

    st.subheader("Actual vs Predicted Weekly Orders")
    chart_df = prediction_best_backtest[["actual", "model", "last_week"]].rename(
        columns={"model": "Predicted", "actual": "Actual", "last_week": "Same as last week"}
    )
    st.line_chart(chart_df)

    prediction_download = prediction_best_backtest.copy().round(1)
    prediction_download.index = prediction_download.index.strftime("%Y-%m-%d")
    prediction_download.index.name = "Week ending"
    st.dataframe(prediction_download, use_container_width=True)
    st.download_button(
        "Download Prediction Evaluation CSV",
        dataframe_csv(prediction_download.reset_index()),
        file_name="SignalSure_Prediction_Evaluation.csv",
        mime="text/csv"
    )


# =====================================================
# COMBINED REPORT DATA
# =====================================================

st.divider()
st.header("6. Download Reports")

summary_rows = [
    ["Report Metric", "Value"],
    ["Report Generated", datetime.now().strftime("%d-%m-%Y %H:%M")],
    ["Datasets Analysed", dataset_count],
    ["Total Missing Values", total_missing],
    ["Exact Duplicate Rows (excluding geolocation)", total_duplicates_business],
    ["Repeated Geolocation Rows (reported separately)", geolocation_duplicates],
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
        money(total_revenue) if total_revenue is not None else "Not available"
    ],
    [
        "Average Order Value",
        money(average_order_value)
        if average_order_value is not None else "Not available"
    ]
]

summary_df = pd.DataFrame(
    summary_rows[1:],
    columns=summary_rows[0]
)

st.download_button(
    "Download Executive Summary CSV",
    dataframe_csv(summary_df),
    file_name="SignalSure_Executive_Summary.csv",
    mime="text/csv"
)


# =====================================================
# PDF REPORT GENERATION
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
        title="SignalSure AI - E-Commerce Business Intelligence & Data Trust Report",
        author="SignalSure AI"
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=23,
        leading=28,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=7
    )

    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#526477"),
        spaceAfter=8
    )

    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=12,
        spaceAfter=7,
        keepWithNext=True
    )

    subheading_style = ParagraphStyle(
        "ReportSubheading",
        parent=styles["Heading3"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#2874A6"),
        spaceBefore=8,
        spaceAfter=5,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#263445"),
        spaceAfter=6
    )

    small_note_style = ParagraphStyle(
        "ReportNote",
        parent=body_style,
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#526477")
    )

    def add_chart(title, labels, series, series_names):
        """Create a compact vector line chart for the PDF."""
        if not labels or not series or not any(len(values) for values in series):
            return

        drawing = Drawing(480, 205)
        chart = HorizontalLineChart()
        chart.x = 48
        chart.y = 43
        chart.width = 405
        chart.height = 135
        chart.data = [list(values) for values in series]
        chart.categoryAxis.categoryNames = list(labels)
        chart.categoryAxis.labels.fontName = "Helvetica"
        chart.categoryAxis.labels.fontSize = 6
        chart.categoryAxis.labels.angle = 35
        chart.categoryAxis.labels.dx = -3
        chart.categoryAxis.labels.dy = -8
        chart.valueAxis.labels.fontName = "Helvetica"
        chart.valueAxis.labels.fontSize = 7
        chart.valueAxis.labels.fillColor = colors.HexColor("#526477")
        chart.valueAxis.strokeColor = colors.HexColor("#AAB7C4")
        chart.categoryAxis.strokeColor = colors.HexColor("#AAB7C4")
        chart.valueAxis.gridStrokeColor = colors.HexColor("#E5EAF0")
        chart.valueAxis.visibleGrid = 1
        chart.lines[0].strokeColor = colors.HexColor("#2874A6")
        chart.lines[0].strokeWidth = 2
        if len(series) > 1:
            chart.lines[1].strokeColor = colors.HexColor("#E67E22")
            chart.lines[1].strokeWidth = 1.8
        if len(series) > 2:
            chart.lines[2].strokeColor = colors.HexColor("#7F8C8D")
            chart.lines[2].strokeWidth = 1.4
        drawing.add(chart)

        legend_text = "   |   ".join(series_names)
        drawing.add(String(
            48, 190, legend_text,
            fontName="Helvetica", fontSize=7,
            fillColor=colors.HexColor("#526477")
        ))
        return [Paragraph(title, subheading_style), drawing, Spacer(1, 5)]

    def add_page_footer(canvas, doc):
        canvas.saveState()
        page_width, _ = A4
        canvas.setStrokeColor(colors.HexColor("#D9E2F3"))
        canvas.setLineWidth(0.6)
        canvas.line(17 * mm, 14 * mm, page_width - 17 * mm, 14 * mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(17 * mm, 9 * mm, "SignalSure AI  |  E-Commerce Data Trust & Analytics")
        canvas.drawRightString(page_width - 17 * mm, 9 * mm, f"Page {doc.page}")
        canvas.restoreState()

    def add_pdf_table(elements, data, widths=None):
        table = Table(
            data,
            colWidths=widths,
            repeatRows=1,
            hAlign="LEFT",
            splitByRow=1
        )
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("LEADING", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D9E2F3")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                colors.white, colors.HexColor("#F2F6FA")
            ]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        elements.append(table)
        elements.append(Spacer(1, 7))

    elements = []

    # Cover heading and report metadata
    elements.append(Spacer(1, 8))
    elements.append(Paragraph("SIGNALSURE AI", title_style))
    elements.append(Paragraph(
        "E-Commerce Business Intelligence &amp; Data Trust Report",
        subtitle_style
    ))
    elements.append(Paragraph(
        f"Generated on: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
        subtitle_style
    ))
    elements.append(Spacer(1, 5))

    # 1. Executive summary
    elements.append(Paragraph("1. Executive Summary", section_style))
    elements.append(Paragraph(
        "This report consolidates business performance, data quality, "
        "payment anomaly and predictive analytics findings from the "
        "available Olist e-commerce datasets.",
        body_style
    ))
    add_pdf_table(elements, summary_rows, [83 * mm, 87 * mm])

    # 2. Business analytics
    elements.append(Paragraph("2. Business Analytics", section_style))
    if business_metrics:
        add_pdf_table(elements, business_metrics, [83 * mm, 87 * mm])
    else:
        elements.append(Paragraph(
            "Business analytics could not be calculated because the required "
            "source datasets or columns were unavailable.", body_style
        ))

    if not monthly_revenue.empty:
        month_labels = monthly_revenue["month"].astype(str).tolist()
        revenue_values = pd.to_numeric(monthly_revenue["revenue"], errors="coerce").fillna(0).tolist()
        chart_flowables = add_chart(
            "Monthly Revenue Trend",
            month_labels,
            [revenue_values],
            ["Delivered item-price revenue (R$)"]
        )
        if chart_flowables:
            elements.extend(chart_flowables)

        monthly_table = [["Month", "Revenue"]]
        for _, row in monthly_revenue.iterrows():
            monthly_table.append([str(row["month"]), money(row["revenue"])])
        add_pdf_table(elements, monthly_table, [83 * mm, 87 * mm])

    if not state_performance.empty:
        elements.append(Paragraph("Top 10 States by Revenue", subheading_style))
        state_table = [["State", "Delivered Orders", "Revenue"]]
        for _, row in state_performance.head(10).iterrows():
            state_table.append([
                str(row["customer_state"]),
                f"{int(row['delivered_orders']):,}",
                money(row["revenue"])
            ])
        add_pdf_table(elements, state_table, [45 * mm, 55 * mm, 70 * mm])

    # 3. Data quality
    elements.append(Paragraph("3. Data Quality Assessment", section_style))
    if not quality_df.empty:
        quality_table = [["Dataset", "Rows", "Missing", "Duplicates"]]
        for _, row in quality_df.iterrows():
            quality_table.append([
                str(row["Dataset"]).replace("_dataset.csv", ""),
                f"{int(row['Rows']):,}",
                f"{int(row['Missing Values']):,}",
                f"{int(row['Exact Duplicate Rows']):,}"
            ])
        add_pdf_table(elements, quality_table, [75 * mm, 30 * mm, 35 * mm, 30 * mm])
        elements.append(Paragraph(
            "Repeated geolocation rows are reported separately because "
            "repeated coordinates are not automatically data errors.",
            small_note_style
        ))
    else:
        elements.append(Paragraph("No dataset quality information was available.", body_style))

    # Keep the anomaly and forecasting results together as a final analysis section.
    elements.append(PageBreak())

    # 4. Anomaly detection
    elements.append(Paragraph("4. Anomaly Detection", section_style))
    if anomaly_metrics:
        add_pdf_table(elements, anomaly_metrics, [83 * mm, 87 * mm])
        elements.append(Paragraph(
            "Interpretation: The IQR method identifies statistical outliers. "
            "An unusual payment is not proof of fraud and requires further investigation.",
            small_note_style
        ))
    else:
        elements.append(Paragraph(
            "Anomaly analysis was unavailable because the required payment data was missing.",
            body_style
        ))

    # 5. Predictive analytics
    elements.append(Paragraph("5. Predictive Analytics", section_style))
    elements.append(Paragraph(prediction_status, body_style))
    if not prediction_scores.empty:
        prediction_table = [["Model / Baseline", "MAE (orders)", "MAPE (%)"]]
        for model_name, row in prediction_scores.iterrows():
            prediction_table.append([
                str(model_name),
                f"{row['MAE (orders)']:.1f}",
                f"{row['MAPE (%)']:.1f}"
            ])
        add_pdf_table(elements, prediction_table, [80 * mm, 45 * mm, 45 * mm])

        pred_labels = [date.strftime("%d %b") for date in prediction_best_backtest.index]
        actual_values = prediction_best_backtest["actual"].astype(float).tolist()
        predicted_values = prediction_best_backtest["model"].astype(float).tolist()
        baseline_values = prediction_best_backtest["last_week"].astype(float).tolist()
        chart_flowables = add_chart(
            "Actual vs Predicted Weekly Orders",
            pred_labels,
            [actual_values, predicted_values, baseline_values],
            ["Actual", "Predicted", "Same as last week"]
        )
        if chart_flowables:
            elements.extend(chart_flowables)

        elements.append(Paragraph(
            f"Best Ridge variant by MAE on the selected 12 test weeks: "
            f"{prediction_best_model}. Each prediction is evaluated one week ahead "
            "using only earlier observations. MAE is measured in orders; MAPE is a percentage.",
            small_note_style
        ))
    else:
        elements.append(Paragraph(
            "Model comparison metrics were not available for this report.", body_style
        ))

    # 6. Methodology and limitations
    elements.append(Paragraph("6. Methodology &amp; Limitations", section_style))
    elements.append(Paragraph(
        "Business revenue is calculated as the sum of order-item prices for "
        "delivered orders. It is not equivalent to total cash collected or "
        "accounting revenue. Data quality counts represent the currently "
        "available raw CSV files. Repeated geolocation rows are shown separately "
        "because repeated coordinates are not automatically errors. Payment "
        "anomalies are statistical outliers identified using the IQR rule, not "
        "confirmed fraud. Forecast evaluation uses historical Olist data "
        "(2017-2018), 12 test weeks and walk-forward testing; results are estimates "
        "and may not generalise to future periods. No raw dataset is modified "
        "by this reporting page.",
        body_style
    ))

    document.build(
        elements,
        onFirstPage=add_page_footer,
        onLaterPages=add_page_footer
    )

    buffer.seek(0)
    return buffer.getvalue()


if st.button("Generate Professional PDF Report", type="primary"):

    try:
        with st.spinner("Generating your PDF report..."):
            pdf_bytes = generate_pdf_report()

        st.success("PDF report generated successfully!")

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


st.divider()

st.caption(
    "SignalSure AI | Automated Reporting Module | "
    "Reports are based on the datasets currently available."
)
