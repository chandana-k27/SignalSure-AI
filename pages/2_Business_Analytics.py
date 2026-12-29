import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from utils.data_loader import load_gold_table


st.title("📈 Business Analytics")

try:
    monthly = load_gold_table("gold_monthly_sales")
    regional = load_gold_table("gold_state_performance")
    payments = load_gold_table("gold_payment_analysis")
    

    state_names = {
        "AC": "Acre", "AL": "Alagoas", "AP": "Amapá",
        "AM": "Amazonas", "BA": "Bahia", "CE": "Ceará",
        "DF": "Federal District", "ES": "Espírito Santo",
        "GO": "Goiás", "MA": "Maranhão", "MT": "Mato Grosso",
        "MS": "Mato Grosso do Sul", "MG": "Minas Gerais",
        "PA": "Pará", "PB": "Paraíba", "PR": "Paraná",
        "PE": "Pernambuco", "PI": "Piauí", "RJ": "Rio de Janeiro",
        "RN": "Rio Grande do Norte", "RS": "Rio Grande do Sul",
        "RO": "Rondônia", "RR": "Roraima", "SC": "Santa Catarina",
        "SP": "São Paulo", "SE": "Sergipe", "TO": "Tocantins"
    }

    states = sorted(regional["customer_state"].dropna().unique())

    selected = st.multiselect(
        "Filter by Brazilian State",
        states,
        default=states,
        format_func=lambda x: f"{x} - {state_names.get(x, x)}"
    )

    filtered = regional[
        regional["customer_state"].isin(selected)
    ]

    st.divider()

    total = filtered["total_revenue"].sum()
    count = filtered["delivered_orders"].sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Product Revenue", f"R$ {total / 1_000_000:.2f}M")
    c2.metric("Delivered Orders", f"{count:,}")
    c3.metric(
        "Average Order Value",
        f"R$ {total / max(count, 1):,.2f}"
    )

    st.subheader("Monthly Revenue")
    monthly = monthly.sort_values("purchase_month")

    st.plotly_chart(
        px.line(
            monthly,
            x="purchase_month",
            y="total_revenue",
            markers=True
        ),
        use_container_width=True
    )

    st.subheader("State-wise Revenue")
    filtered = filtered.copy()
    filtered["State"] = filtered["customer_state"].map(state_names)

    st.plotly_chart(
        px.bar(filtered, x="State", y="total_revenue"),
        use_container_width=True
    )

    st.subheader("Payment Methods")
    st.plotly_chart(
        px.pie(
            payments,
            names="payment_type",
            values="total_payment_value",
            hole=0.4
        ),
        use_container_width=True
    )

    st.success("Business Analytics loaded successfully from Databricks!")

except Exception as e:
    st.error(f"Unable to load Databricks analytics: {e}")
