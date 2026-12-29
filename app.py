
import streamlit as st

st.set_page_config(
    page_title="SignalSure AI",
    page_icon="📊",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main-title {
    font-size: 42px;
    font-weight: 750;
    color: #55A6F7;
    margin-bottom: 5px;
}
.subtitle {
    font-size: 17px;
    color: #AAB4C3;
}
.module-card {
    background: rgba(120, 130, 150, 0.10);
    border: 1px solid rgba(150, 160, 180, 0.25);
    border-radius: 12px;
    padding: 20px;
    min-height: 145px;
    margin-bottom: 15px;
}
.module-card h3 {
    font-size: 19px;
    margin-bottom: 10px;
}
.module-card p {
    color: #AAB4C3;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="main-title">📊 SignalSure AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">E-Commerce Data Trust, '
    'Anomaly Detection & Predictive Analytics Platform</div>',
    unsafe_allow_html=True
)

st.markdown("---")

# Welcome section
st.header("Welcome to SignalSure AI")

st.write("""
SignalSure AI is an intelligent e-commerce data analytics
platform designed to transform raw data into reliable
business insights.

The platform combines data management, business analytics,
data quality assessment, anomaly detection and predictive
analytics to support informed business decisions.
""")

st.markdown("---")

# Platform overview
st.header("Platform Overview")

col1, col2, col3 = st.columns(3)

modules = [
    ("📁 Data Management",
     "Upload, preview, clean and integrate e-commerce datasets."),
    ("📈 Business Analytics",
     "Analyse revenue, orders, monthly trends and regional performance."),
    ("🛡️ Data Quality & Trust",
     "Identify missing, duplicate and invalid values and calculate the Data Trust Score."),
    ("🚨 Anomaly Detection",
     "Identify unusual payment transactions using statistical methods."),
    ("🔮 Predictive Analytics",
     "Forecast weekly order volumes and compare prediction models."),
    ("📑 Reports & Insights",
     "Explore consolidated business, data quality and analytical reports.")
]

for i, (name, description) in enumerate(modules):
    with [col1, col2, col3][i % 3]:
        st.markdown(f"""
        <div class="module-card">
            <h3>{name}</h3>
            <p>{description}</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# Workflow
st.header("How SignalSure AI Works")

steps = [
    ("01", "Data Collection", "Upload e-commerce datasets."),
    ("02", "Data Preparation", "Clean and prepare data for analysis."),
    ("03", "Business Analysis", "Explore business performance and trends."),
    ("04", "Anomaly Detection", "Identify unusual transactions."),
    ("05", "Prediction", "Forecast future order volumes."),
    ("06", "Reporting", "Generate reports and analytical insights.")
]

for number, title, description in steps:
    c1, c2 = st.columns([1, 5])
    with c1:
        st.markdown(f"### {number}")
    with c2:
        st.markdown(f"**{title}**")
        st.caption(description)

st.markdown("---")

# Dataset information
st.header("Dataset Information")

st.write("""
**Dataset:** Brazilian E-Commerce Public Dataset by Olist

SignalSure AI uses the Olist e-commerce dataset to examine
customer orders, payments, products, sellers and delivery
performance.
""")

st.markdown("---")

# Technology stack
st.header("Technology Stack")

st.write(
    "Python  |  Streamlit  |  Pandas  |  Scikit-learn"
)

st.markdown("---")

# Footer
st.caption(
    "SignalSure AI | E-Commerce Data Intelligence Platform"
)

st.caption(
    "Transforming E-Commerce Data into Reliable Business Insights"
)

st.info(
    "Select a module from the sidebar to explore the platform."
)
