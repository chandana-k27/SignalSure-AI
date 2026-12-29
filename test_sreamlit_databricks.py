
import streamlit as st
import pandas as pd
from databricks import sql

st.title("SignalSure AI – Databricks Test")

config = st.secrets["databricks"]

@st.cache_resource
def get_connection():
    return sql.connect(
        server_hostname=config["server_hostname"],
        http_path=config["http_path"],
        access_token=config["access_token"]
    )

try:
    conn = get_connection()

    query = """
    SELECT *
    FROM workspace.signalsure_ai.gold_monthly_sales
    LIMIT 5
    """

    with conn.cursor() as cur:
        cur.execute(query)
        rows = cur.fetchall()
        columns = [col[0] for col in cur.description]

    df = pd.DataFrame(rows, columns=columns)

    st.success("Databricks connected successfully!")
    st.subheader("Gold Monthly Sales")
    st.dataframe(df, use_container_width=True)

except Exception as e:
    st.error(f"Connection failed: {e}")
