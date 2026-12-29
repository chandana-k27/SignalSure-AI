
import streamlit as st
import pandas as pd
import plotly.express as px

from utils.data_loader import load_dataset

# ==================================================
# SIGNALSURE AI - BUSINESS ANALYTICS
# ==================================================

st.title("📈 Business Analytics")

st.markdown(
    "Explore revenue trends, regional performance "
    "and customer payment behaviour."
)

# ==================================================
# 1. DATA SOURCE
# ==================================================

source = st.session_state.get("signalsure_active_source")

if source not in ["Local CSV", "Databricks"]:
    source = st.selectbox(
        "Select Data Source",
        ["Local CSV", "Databricks"],
        key="business_analytics_source",
    )

st.info(f"Analytics Data Source: {source}")

# ==================================================
# 2. STATE NAMES
# ==================================================

STATE_NAMES = {
    "AC": "Acre", "AL": "Alagoas", "AP": "Amapá",
    "AM": "Amazonas", "BA": "Bahia", "CE": "Ceará",
    "DF": "Federal District", "ES": "Espírito Santo",
    "GO": "Goiás", "MA": "Maranhão", "MT": "Mato Grosso",
    "MS": "Mato Grosso do Sul", "MG": "Minas Gerais",
    "PA": "Pará", "PB": "Paraíba", "PR": "Paraná",
    "PE": "Pernambuco", "PI": "Piauí", "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte", "RS": "Rio Grande do Sul",
    "RO": "Rondônia", "RR": "Roraima", "SC": "Santa Catarina",
    "SP": "São Paulo", "SE": "Sergipe", "TO": "Tocantins",
}

# ==================================================
# 3. DATA LOADING FUNCTIONS
# ==================================================

def load_csv_analytics():
    """Build analytics from original Olist CSV datasets."""

    orders = load_dataset("olist_orders_dataset.csv")
    items = load_dataset("olist_order_items_dataset.csv")
    customers = load_dataset("olist_customers_dataset.csv")
    payments = load_dataset("olist_order_payments_dataset.csv")

    required = {
        "orders": ["order_id", "customer_id", "order_purchase_timestamp"],
        "items": ["order_id", "price"],
        "customers": ["customer_id", "customer_state"],
        "payments": ["order_id", "payment_type", "payment_value"],
    }

    datasets = {
        "orders": orders,
        "items": items,
        "customers": customers,
        "payments": payments,
    }

    for name, columns in required.items():
        missing = [c for c in columns if c not in datasets[name].columns]
        if missing:
            raise ValueError(
                f"{name} dataset is missing required columns: {missing}"
            )

    # Prepare orders and items.
    orders = orders.copy()
    items = items.copy()
    customers = customers.copy()
    payments = payments.copy()

    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"],
        errors="coerce"
    )

    items["price"] = pd.to_numeric(
        items["price"], errors="coerce"
    ).fillna(0)

    payments["payment_value"] = pd.to_numeric(
        payments["payment_value"], errors="coerce"
    ).fillna(0)

    # Calculate product revenue by order.
    order_revenue = (
        items.groupby("order_id", as_index=False)["price"]
        .sum()
        .rename(columns={"price": "total_revenue"})
    )

    # Combine order and customer information.
    order_data = orders.merge(
        order_revenue,
        on="order_id",
        how="inner"
    )

    order_data = order_data.merge(
        customers[["customer_id", "customer_state"]],
        on="customer_id",
        how="left"
    )

    # Monthly revenue.
    monthly = order_data.dropna(
        subset=["order_purchase_timestamp"]
    ).copy()

    monthly["purchase_month"] = (
        monthly["order_purchase_timestamp"].dt.to_period("M").astype(str)
    )

    monthly = (
        monthly.groupby("purchase_month", as_index=False)["total_revenue"]
        .sum()
        .sort_values("purchase_month")
    )

    # Regional revenue and delivered orders.
    regional = (
        order_data.groupby("customer_state", as_index=False)
        .agg(
            total_revenue=("total_revenue", "sum"),
            delivered_orders=(
                "order_id",
                lambda x: x[
                    x.isin(
                        orders.loc[
                            orders["order_status"].eq("delivered"),
                            "order_id"
                        ]
                    )
                ].nunique()
            ) if "order_status" in orders.columns else ("order_id", "nunique")
        )
    )

    # Payment method analysis.
    payment_analysis = (
        payments.groupby("payment_type", as_index=False)
        ["payment_value"].sum()
        .rename(columns={"payment_value": "total_payment_value"})
    )

    return monthly, regional, payment_analysis


def load_databricks_analytics():
    """Load existing Gold analytical tables from Databricks."""

    monthly = load_dataset("gold_monthly_sales")
    regional = load_dataset("gold_state_performance")
    payments = load_dataset("gold_payment_analysis")

    required = {
        "Monthly Sales": (
            monthly,
            ["purchase_month", "total_revenue"]
        ),
        "State Performance": (
            regional,
            ["customer_state", "total_revenue", "delivered_orders"]
        ),
        "Payment Analysis": (
            payments,
            ["payment_type", "total_payment_value"]
        ),
    }

    for name, (df, columns) in required.items():
        missing = [c for c in columns if c not in df.columns]

        if missing:
            raise ValueError(
                f"Databricks {name} table is missing columns: {missing}"
            )

    return monthly, regional, payments


# ==================================================
# 4. LOAD ANALYTICS DATA
# ==================================================

try:

    with st.spinner("Preparing business analytics..."):

        if source == "Local CSV":
            monthly, regional, payments = load_csv_analytics()
        else:
            monthly, regional, payments = load_databricks_analytics()

    # Normalize numeric columns.
    for df, column in [
        (monthly, "total_revenue"),
        (regional, "total_revenue"),
        (regional, "delivered_orders"),
        (payments, "total_payment_value"),
    ]:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    if monthly.empty or regional.empty or payments.empty:
        st.warning(
            "One or more analytical datasets contain no records."
        )
        st.stop()

    # ==================================================
    # 5. REGIONAL FILTER
    # ==================================================

    st.divider()
    st.subheader("🌎 Regional Analysis")

    regional["customer_state"] = (
        regional["customer_state"].astype(str).str.strip().str.upper()
    )

    states = sorted(
        regional["customer_state"].dropna().unique().tolist()
    )

    selected_states = st.multiselect(
        "Filter by Brazilian State",
        states,
        default=states,
        format_func=lambda x: (
            f"{x} - {STATE_NAMES.get(x, x)}"
        ),
        key="business_state_filter",
    )

    filtered = regional[
        regional["customer_state"].isin(selected_states)
    ].copy()

    # ==================================================
    # 6. BUSINESS KPI METRICS
    # ==================================================

    st.divider()
    st.subheader("📊 Business Performance")

    total_revenue = filtered["total_revenue"].sum()
    delivered_orders = filtered["delivered_orders"].sum()

    average_order_value = (
        total_revenue / delivered_orders
        if delivered_orders > 0 else 0
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Product Revenue",
        f"R$ {total_revenue:,.2f}"
    )

    c2.metric(
        "Delivered Orders",
        f"{delivered_orders:,.0f}"
    )

    c3.metric(
        "Average Order Value",
        f"R$ {average_order_value:,.2f}"
    )

    # ==================================================
    # 7. MONTHLY REVENUE
    # ==================================================

    st.divider()
    st.subheader("📅 Monthly Revenue")

    monthly = monthly.copy()

    monthly["purchase_month"] = pd.to_datetime(
        monthly["purchase_month"],
        errors="coerce"
    )

    monthly = monthly.dropna(
        subset=["purchase_month"]
    ).sort_values("purchase_month")

    if not monthly.empty:

        monthly["Month"] = monthly[
            "purchase_month"
        ].dt.strftime("%b %Y")

        fig_monthly = px.line(
            monthly,
            x="Month",
            y="total_revenue",
            markers=True,
            labels={
                "Month": "Purchase Month",
                "total_revenue": "Revenue (R$)",
            },
            title="Monthly Product Revenue",
        )

        st.plotly_chart(
            fig_monthly,
            use_container_width=True,
        )

    else:
        st.info("Monthly revenue information is unavailable.")

    # ==================================================
    # 8. STATE-WISE REVENUE
    # ==================================================

    st.divider()
    st.subheader("🗺️ State-wise Revenue")

    if not filtered.empty:

        filtered["State"] = filtered[
            "customer_state"
        ].map(
            lambda x: STATE_NAMES.get(x, x)
        )

        fig_state = px.bar(
            filtered.sort_values(
                "total_revenue", ascending=False
            ),
            x="State",
            y="total_revenue",
            labels={
                "State": "Brazilian State",
                "total_revenue": "Revenue (R$)",
            },
            title="Revenue by State",
        )

        st.plotly_chart(
            fig_state,
            use_container_width=True,
        )

    else:
        st.info("No states selected.")

    # ==================================================
    # 9. PAYMENT ANALYSIS
    # ==================================================

    st.divider()
    st.subheader("💳 Payment Methods")

    payment_chart = payments[
        payments["total_payment_value"] > 0
    ].copy()

    if not payment_chart.empty:

        fig_payment = px.pie(
            payment_chart,
            names="payment_type",
            values="total_payment_value",
            hole=0.4,
            title="Payment Distribution by Value",
        )

        st.plotly_chart(
            fig_payment,
            use_container_width=True,
        )

    else:
        st.info("Payment information is unavailable.")

    # ==================================================
    # 10. STATUS
    # ==================================================

    st.success(
        f"Business Analytics successfully loaded using {source}."
    )

except Exception as error:

    st.error(
        f"Unable to load Business Analytics: {error}"
    )

    st.info(
        "For CSV mode, ensure the four original Olist datasets "
        "are available in data/raw. For Databricks mode, "
        "check the Gold table connection and column names."
    )
