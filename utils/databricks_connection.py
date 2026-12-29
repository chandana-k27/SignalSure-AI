
import streamlit as st
import pandas as pd
from databricks import sql


@st.cache_resource
def get_connection():
    """Create a reusable Databricks connection."""

    config = st.secrets["databricks"]

    return sql.connect(
        server_hostname=config["server_hostname"],
        http_path=config["http_path"],
        access_token=config["access_token"]
    )


def read_sql(query):
    """Execute SQL and return results as a DataFrame."""

    connection = get_connection()

    with connection.cursor() as cursor:
        cursor.execute(query)
        rows = cursor.fetchall()
        columns = [column[0] for column in cursor.description]

    return pd.DataFrame(rows, columns=columns)

