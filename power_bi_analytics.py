"""
SignalSure AI — Power BI Analytics section for Streamlit.

This is a Streamlit-native recreation of the five pages in the supplied
SignalSure_AI_PowerBI_Report.pbix. It reads the same Databricks Gold tables.
It does NOT embed or execute the PBIX file, and does not require Power BI Service.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st


# Tables and columns below were read from the supplied PBIX report definition.
DEFAULT_SCHEMA = "signalsure_ai"
TABLES = {
    "orders": "gold_order_summary",
    "monthly": "gold_monthly_sales",
    "category": "gold_category_performance",
    "state": "gold_state_performance",
    "payments": "gold_payment_analysis",
    "quality": "gold_data_quality",
    "anomalies": "gold_payment_anomalies",
    "weekly": "gold_weekly_predictions",
    "forecast_metrics": "gold_forecast_metrics",
}

NAVY = "#101B2D"
BLUE = "#78A6E8"
TEAL = "#45C4B0"
PURPLE = "#A78BFA"
ORANGE = "#F4B860"


def _setting(*names: str, default: str | None = None) -> str | None:
    """Read a setting from Streamlit secrets first, then environment variables."""
    for name in names:
        try:
            value = st.secrets.get(name)
            if value:
                return str(value)
        except Exception:
            pass
        value = os.getenv(name.upper())
        if value:
            return value
    return default


def _db_config() -> dict[str, str]:
    # Supports a [databricks] section or flat secrets.toml keys.
    section: dict[str, Any] = {}
    try:
        section = dict(st.secrets.get("databricks", {}))
    except Exception:
        pass

    def pick(*keys: str, default: str | None = None) -> str | None:
        for key in keys:
            value = section.get(key)
            if value:
                return str(value)
        return _setting(*keys, default=default)

    host = pick("server_hostname", "host", "DATABRICKS_SERVER_HOSTNAME")
    http_path = pick("http_path", "DATABRICKS_HTTP_PATH")
    token = pick("access_token", "token", "DATABRICKS_ACCESS_TOKEN")
    schema = pick("schema", "database", "DATABRICKS_SCHEMA", default=DEFAULT_SCHEMA)

    missing = [
        label for label, value in (
            ("server_hostname", host),
            ("http_path", http_path),
            ("access_token", token),
        ) if not value
    ]
    if missing:
        raise RuntimeError(
            "Databricks connection settings are missing: "
            + ", ".join(missing)
            + ". Reuse the same host, HTTP path and access token already used "
              "by your working SignalSure AI Databricks connection."
        )

    return {
        "server_hostname": host.replace("https://", "").rstrip("/"),
        "http_path": http_path,
        "access_token": token,
        "schema": schema or DEFAULT_SCHEMA,
    }


def _qualified(table_key: str) -> str:
    cfg = _db_config()
    table = TABLES[table_key]
    # Identifiers are fixed in this file; schema is restricted to safe characters.
    schema = cfg["schema"]
    if not all(ch.isalnum() or ch == "_" for ch in schema):
        raise RuntimeError("Databricks schema must contain only letters, numbers or underscores.")
    return f"`{schema}`.`{table}`"


@st.cache_data(ttl=300, show_spinner=False)
def _read_sql(sql_text: str) -> pd.DataFrame:
    """Execute a read-only query and cache the result for five minutes."""
    from databricks import sql as databricks_sql

    cfg = _db_config()
    connection = databricks_sql.connect(
        server_hostname=cfg["server_hostname"],
        http_path=cfg["http_path"],
        access_token=cfg["access_token"],
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(sql_text)
            rows = cursor.fetchall()
            columns = [column[0] for column in cursor.description] if cursor.description else []
        return pd.DataFrame(rows, columns=columns)
    finally:
        connection.close()


def _load(table_key: str, columns: list[str] | None = None) -> pd.DataFrame:
    table = _qualified(table_key)
    selection = ", ".join(f"`{c}`" for c in columns) if columns else "*"
    return _read_sql(f"SELECT {selection} FROM {table}")


def _safe_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0)


def _metric_row(df: pd.DataFrame, column: str, operation: str = "sum") -> float:
    if df.empty or column not in df.columns:
        return 0.0
    values = _safe_num(df[column])
    if operation == "mean":
        return float(values.mean()) if len(values) else 0.0
    return float(values.sum())


def _money(value: float) -> str:
    return f"R$ {value:,.2f}"


def _heading(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div style="background:{NAVY};padding:18px 22px;border-radius:14px;
                    border:1px solid #263A56;margin-bottom:18px">
          <div style="font-size:24px;font-weight:700;color:#F3F6FC">{title}</div>
          <div style="font-size:13px;color:#AAB8CC;margin-top:5px">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _show_chart(fig) -> None:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#DCE5F2",
        margin=dict(l=12, r=12, t=42, b=12),
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(160,180,210,0.14)")
    st.plotly_chart(fig, use_container_width=True)


def _load_page_data() -> dict[str, pd.DataFrame]:
    """Load the same Gold tables referenced by the five PBIX pages."""
    with st.spinner("Loading Power BI Analytics data from Databricks Gold tables..."):
        return {
            "orders": _load("orders"),
            "monthly": _load("monthly"),
            "category": _load("category"),
            "state": _load("state"),
            "payments": _load("payments"),
            "quality": _load("quality"),
            "anomalies": _load("anomalies"),
            "weekly": _load("weekly"),
            "forecast_metrics": _load("forecast_metrics"),
        }


def _executive(data: dict[str, pd.DataFrame]) -> None:
    _heading("Executive Overview", "Revenue, orders, customers and overall business performance")
    orders, monthly = data["orders"], data["monthly"]

    revenue = _metric_row(orders, "item_revenue")
    order_count = orders["order_id"].nunique() if "order_id" in orders else 0
    customer_count = orders["customer_unique_id"].nunique() if "customer_unique_id" in orders else 0
    aov = _metric_row(monthly, "average_order_value", "mean")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", _money(revenue))
    c2.metric("Total Orders", f"{order_count:,}")
    c3.metric("Unique Customers", f"{customer_count:,}")
    c4.metric("Average Order Value", _money(aov))

    left, right = st.columns(2)
    if {"purchase_month", "total_revenue"}.issubset(monthly.columns):
        m = monthly.copy()
        m["total_revenue"] = _safe_num(m["total_revenue"])
        m = m.sort_values("purchase_month")
        with left:
            _show_chart(px.line(m, x="purchase_month", y="total_revenue",
                                markers=True, title="Monthly Revenue Trend",
                                color_discrete_sequence=[BLUE]))
    else:
        left.info("Monthly revenue chart unavailable: expected purchase_month and total_revenue.")

    if {"order_status", "order_id"}.issubset(orders.columns):
        status = orders.groupby("order_status", dropna=False)["order_id"].nunique().reset_index(name="orders")
        with right:
            _show_chart(px.pie(status, names="order_status", values="orders",
                               hole=0.58, title="Order Status Distribution",
                               color_discrete_sequence=[BLUE, TEAL, PURPLE, ORANGE]))
    else:
        right.info("Order status chart unavailable: expected order_status and order_id.")

    cat = data["category"]
    if {"product_category_name_english", "total_revenue"}.issubset(cat.columns):
        c = cat.copy()
        c["total_revenue"] = _safe_num(c["total_revenue"])
        c = c.nlargest(10, "total_revenue")
        _show_chart(px.bar(c.sort_values("total_revenue"),
                           x="total_revenue", y="product_category_name_english",
                           orientation="h", title="Top Performing Categories",
                           color_discrete_sequence=[TEAL]))


def _sales(data: dict[str, pd.DataFrame]) -> None:
    _heading("Sales & Business Analytics", "Monthly trends, category performance, regional sales and payment insights")
    monthly, category = data["monthly"], data["category"]
    state, payments = data["state"], data["payments"]

    c1, c2 = st.columns(2)
    if {"purchase_month", "total_revenue"}.issubset(monthly.columns):
        m = monthly.copy()
        m["total_revenue"] = _safe_num(m["total_revenue"])
        m = m.sort_values("purchase_month")
        with c1:
            _show_chart(px.line(m, x="purchase_month", y="total_revenue",
                                markers=True, title="Monthly Revenue"))
    else:
        c1.info("Monthly chart unavailable: required columns not found.")

    if {"product_category_name_english", "total_revenue"}.issubset(category.columns):
        c = category.copy()
        c["total_revenue"] = _safe_num(c["total_revenue"])
        c = c.nlargest(12, "total_revenue")
        with c2:
            _show_chart(px.bar(c, x="product_category_name_english", y="total_revenue",
                               title="Revenue by Product Category",
                               color_discrete_sequence=[BLUE]))
            st.caption("Scroll horizontally to view all category labels if needed.")

    c3, c4 = st.columns(2)
    if {"customer_state", "total_revenue"}.issubset(state.columns):
        s = state.copy()
        s["total_revenue"] = _safe_num(s["total_revenue"])
        s = s.nlargest(15, "total_revenue")
        with c3:
            _show_chart(px.treemap(s, path=["customer_state"], values="total_revenue",
                                   title="Regional Revenue by State",
                                   color="total_revenue", color_continuous_scale="Blues"))
    else:
        c3.info("Regional chart unavailable: required columns not found.")

    if {"payment_type", "total_payment_value"}.issubset(payments.columns):
        p = payments.copy()
        p["total_payment_value"] = _safe_num(p["total_payment_value"])
        with c4:
            _show_chart(px.pie(p, names="payment_type", values="total_payment_value",
                               hole=0.55, title="Payment Value by Type"))
    else:
        c4.info("Payment chart unavailable: required columns not found.")

    if {"payment_type", "total_orders"}.issubset(payments.columns):
        p = payments.copy()
        p["total_orders"] = _safe_num(p["total_orders"])
        _show_chart(px.bar(p, x="payment_type", y="total_orders",
                           title="Orders by Payment Type",
                           color_discrete_sequence=[PURPLE]))


def _quality(data: dict[str, pd.DataFrame]) -> None:
    _heading("Data Quality & Trust", "Completeness, uniqueness, missing values and data trust indicators")
    q = data["quality"]
    if q.empty:
        st.warning("The gold_data_quality table returned no rows.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Average Trust Score", f"{_metric_row(q, 'Trust_Score', 'mean'):.2f}")
    c2.metric("Total Rows", f"{_metric_row(q, 'Total_Rows'):,.0f}")
    c3.metric("Total Missing Values", f"{_metric_row(q, 'Total_Missing'):,.0f}")

    required = {"Dataset", "Completeness_Score", "Uniqueness_Score"}
    if required.issubset(q.columns):
        _show_chart(px.bar(q, x="Dataset", y=["Completeness_Score", "Uniqueness_Score"],
                           barmode="group", title="Completeness vs Uniqueness by Dataset",
                           color_discrete_sequence=[BLUE, TEAL]))

    if {"Dataset", "Total_Missing", "Unexpected_Missing"}.issubset(q.columns):
        _show_chart(px.bar(q, x="Dataset", y=["Total_Missing", "Unexpected_Missing"],
                           barmode="group", title="Missing Value Analysis",
                           color_discrete_sequence=[ORANGE, PURPLE]))

    if {"Dataset", "Duplicate_Rows"}.issubset(q.columns):
        _show_chart(px.bar(q, x="Dataset", y="Duplicate_Rows",
                           title="Duplicate Rows by Dataset",
                           color_discrete_sequence=[ORANGE]))

    if {"Dataset", "Trust_Score"}.issubset(q.columns):
        _show_chart(px.bar(q, x="Dataset", y="Trust_Score",
                           title="Data Trust Score by Dataset",
                           color_discrete_sequence=[TEAL]))
    with st.expander("View underlying data quality results"):
        st.dataframe(q, use_container_width=True, hide_index=True)


def _anomalies(data: dict[str, pd.DataFrame]) -> None:
    _heading("Anomaly Detection", "Payment anomaly distribution, affected orders and threshold review")
    a = data["anomalies"]
    if a.empty:
        st.warning("The gold_payment_anomalies table returned no rows.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Records Returned", f"{len(a):,}")
    if "order_id" in a:
        c2.metric("Unique Orders", f"{a['order_id'].nunique():,}")
    else:
        c2.metric("Unique Orders", "—")
    c3.metric("Payment Value", _money(_metric_row(a, "payment_value")))

    left, right = st.columns(2)
    if {"anomaly_status", "order_id"}.issubset(a.columns):
        status = a.groupby("anomaly_status", dropna=False)["order_id"].nunique().reset_index(name="orders")
        with left:
            _show_chart(px.pie(status, names="anomaly_status", values="orders",
                               hole=0.55, title="Anomaly Status Distribution"))
    else:
        left.info("Status chart unavailable: expected anomaly_status and order_id.")

    if {"anomaly_status", "payment_value"}.issubset(a.columns):
        x = a.copy()
        x["payment_value"] = _safe_num(x["payment_value"])
        with right:
            _show_chart(px.box(x, x="anomaly_status", y="payment_value",
                               title="Payment Values by Anomaly Status",
                               color="anomaly_status"))
    else:
        right.info("Payment chart unavailable: expected anomaly_status and payment_value.")

    if {"payment_type", "order_id"}.issubset(a.columns):
        p = a.groupby("payment_type")["order_id"].nunique().reset_index(name="orders")
        _show_chart(px.bar(p, x="payment_type", y="orders",
                           title="Affected Orders by Payment Type",
                           color_discrete_sequence=[PURPLE]))

    display_cols = [c for c in ["order_id", "payment_value", "lower_limit",
                                "upper_limit", "payment_type", "anomaly_status"] if c in a.columns]
    if display_cols:
        st.subheader("Affected order details")
        st.dataframe(a[display_cols], use_container_width=True, hide_index=True)


def _prediction(data: dict[str, pd.DataFrame]) -> None:
    _heading("Predictive Analysis", "Weekly actual orders, predicted orders and forecast accuracy")
    w, fm = data["weekly"], data["forecast_metrics"]
    if w.empty:
        st.warning("The gold_weekly_predictions table returned no rows.")
        return

    actual = _metric_row(w, "Actual_Orders", "mean")
    predicted = _metric_row(w, "Predicted_Orders", "mean")
    mape = _metric_row(fm, "MAPE_Percent", "mean")

    c1, c2, c3 = st.columns(3)
    c1.metric("Average Actual Orders", f"{actual:,.1f}")
    c2.metric("Average Predicted Orders", f"{predicted:,.1f}")
    c3.metric("MAPE", f"{mape:.2f}%" if "MAPE_Percent" in fm.columns else "—")

    if {"Week", "Predicted_Orders", "Actual_Orders"}.issubset(w.columns):
        p = w.copy()

        p["Week"] = pd.to_datetime(p["Week"], errors="coerce")
        p["Actual_Orders"] = _safe_num(p["Actual_Orders"])
        p["Predicted_Orders"] = _safe_num(p["Predicted_Orders"])

        p = p.dropna(subset=["Week"])
        p = (
            p.groupby("Week", as_index=False)[
                ["Actual_Orders", "Predicted_Orders"]
            ]
            .sum()
            .sort_values("Week")
        )

        _show_chart(
            px.line(
                p,
                x="Week",
                y=["Actual_Orders", "Predicted_Orders"],
                markers=True,
                title="Actual vs Predicted Weekly Orders",
                color_discrete_sequence=[TEAL, BLUE],
            )
        )

        p["Forecast_Difference"] = (
            p["Predicted_Orders"] - p["Actual_Orders"]
        )

        _show_chart(
            px.bar(
                p,
                x="Week",
                y="Forecast_Difference",
                title="Weekly Forecast Difference",
                color_discrete_sequence=[PURPLE],
            )
        )
    with st.expander("View forecast metrics"):
        st.dataframe(fm, use_container_width=True, hide_index=True)
        st.dataframe(w, use_container_width=True, hide_index=True)


def render_power_bi_analytics() -> None:
    """Call this function from the main SignalSure AI navigation route."""
    st.markdown(
        """
        <style>
        .stApp { background: #0B1423; }
        div[data-testid="stMetric"] {
          background: #142238; border: 1px solid #263A56;
          padding: 14px 16px; border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Power BI Analytics")
    st.caption("Streamlit-native companion to the five-page SignalSure AI Power BI report.")

    if st.button("Refresh Databricks data", type="primary"):
        _read_sql.clear()
        st.rerun()

    try:
        data = _load_page_data()
    except Exception as exc:
        st.error("Could not load the Power BI Analytics data from Databricks.")
        st.exception(exc)
        st.info(
            "Use the same Databricks host, HTTP path and access token as the existing "
            "working SignalSure AI connection. No Power BI sign-in is needed for this page."
        )
        return

    tabs = st.tabs([
        "Executive Overview",
        "Sales & Business Analytics",
        "Data Quality & Trust",
        "Anomaly Detection",
        "Predictive Analysis",
    ])
    with tabs[0]:
        _executive(data)
    with tabs[1]:
        _sales(data)
    with tabs[2]:
        _quality(data)
    with tabs[3]:
        _anomalies(data)
    with tabs[4]:
        _prediction(data)

    st.caption(
        "Data source: SignalSure AI Databricks Gold tables. "
        "This page recreates the report visuals in Streamlit; it is not a live Power BI iframe."
    )
