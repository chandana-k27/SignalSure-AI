"""Reliable Databricks SQL connection for SignalSure AI."""
from __future__ import annotations

from typing import Any
import pandas as pd
import streamlit as st

try:
    from databricks import sql
except ImportError:  # Allows the app to start and show a useful setup error.
    sql = None


def _settings() -> dict[str, str]:
    """Read credentials from Streamlit secrets; never hard-code credentials."""
    try:
        cfg = st.secrets["databricks"]
    except Exception as exc:
        raise RuntimeError(
            'Missing [databricks] settings. Add server_hostname, http_path, '
            'and access_token under Streamlit Cloud → App settings → Secrets.'
        ) from exc

    required = ("server_hostname", "http_path", "access_token")
    missing = [key for key in required if not str(cfg.get(key, "")).strip()]
    if missing:
        raise RuntimeError(
            "Databricks secrets are incomplete. Missing: " + ", ".join(missing)
        )

    return {key: str(cfg[key]).strip() for key in required}


def test_connection() -> tuple[bool, str]:
    """Test authentication and return a readable status."""
    if sql is None:
        return False, "Missing package databricks-sql-connector. Add it to requirements.txt."
    try:
        cfg = _settings()
        with sql.connect(
            server_hostname=cfg["server_hostname"],
            http_path=cfg["http_path"],
            access_token=cfg["access_token"],
        ) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return True, "Databricks SQL connection successful."
    except Exception as exc:
        return False, f"Databricks connection failed: {exc}"


def read_sql(query: str, params: Any = None) -> pd.DataFrame:
    """Execute a read-only SQL query and return a pandas DataFrame."""
    if sql is None:
        raise RuntimeError(
            "databricks-sql-connector is not installed. Check requirements.txt "
            "and wait for Streamlit Cloud to finish rebuilding."
        )

    cfg = _settings()
    with sql.connect(
        server_hostname=cfg["server_hostname"],
        http_path=cfg["http_path"],
        access_token=cfg["access_token"],
    ) as conn:
        with conn.cursor() as cur:
            if params is None:
                cur.execute(query)
            else:
                cur.execute(query, params)
            rows = cur.fetchall()
            columns = [col[0] for col in cur.description] if cur.description else []
    return pd.DataFrame(rows, columns=columns)


def quote_identifier(identifier: str) -> str:
    """Safely quote a Databricks catalog/schema/table identifier."""
    parts = [p.strip() for p in identifier.split(".")]
    if not parts or any(not p or not all(ch.isalnum() or ch == "_" for ch in p) for p in parts):
        raise ValueError(f"Invalid Databricks table identifier: {identifier!r}")
    return ".".join(f"`{p}`" for p in parts)
