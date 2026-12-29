# SignalSure AI
### E-Commerce Data Trust, Anomaly Detection & Predictive Analytics Platform

**Domain:** Data Analytics

## Project Overview

SignalSure AI is an integrated data analytics platform designed to improve e-commerce data reliability through data management, business analytics, data quality assessment, anomaly detection and predictive analytics.

The platform uses the Olist e-commerce dataset to transform raw data into meaningful business insights.

## Key Features

1. **Data Management**
   - CSV upload and data preview.
   - Multi-table integration and data preparation.

2. **Business Analytics**
   - Sales and order trend analysis.
   - Category and regional performance insights.

3. **Data Quality & Trust**
   - Missing value and duplicate detection.
   - Data consistency validation.
   - Data Trust Score and cleaning recommendations.

4. **Anomaly Detection**
   - Statistical anomaly identification.
   - Isolation Forest-based detection.
   - Business impact assessment.

5. **Predictive Analytics**
   - Weekly order-volume forecasting.
   - Actual versus predicted comparison.

6. **Reporting**
   - Analytical dashboards.
   - Summary reports and CSV exports.

## Technology Stack

- Python
- Streamlit
- Pandas
- Databricks
- SQL
- Power BI
- Scikit-learn
- Git & GitHub

## Project Architecture

Raw E-Commerce Data → Data Management → Data Cleaning → Data Quality Assessment → Business Analytics → Anomaly Detection → Predictive Analytics → Reporting

## Dataset

Olist Brazilian E-Commerce Public Dataset, obtained from Kaggle.

## Project Structure

- `app.py` – Main Streamlit application
- `pages/` – Application modules
- `utils/` – Reusable utilities and data processing
- `power_bi_analytics.py` – Power BI-related integration
- `requirements.txt` – Python dependencies

## Installation & Execution

1. Clone the repository.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Configure Databricks credentials using Streamlit secrets.
4. Run the application:

```bash
streamlit run app.py
```

## Project Objective

To build a reliable and integrated analytics platform that transforms e-commerce data into trusted insights, identifies unusual patterns and supports data-driven business decisions.

---

**Project:** SignalSure AI  
**Developer:** Chandana K
