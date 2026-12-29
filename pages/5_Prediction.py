import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.data_loader import load_dataset,load_gold_table

# ---------- 1. SETTINGS ----------
START, END = "2017-01-01", "2018-08-31"   # change END to "2018-08-19" if the last week looks cut off
LAGS = 4
VARIANTS = {
    "Ridge + trend": dict(use_trend=True, predict_change=False),
    "Ridge, no trend": dict(use_trend=False, predict_change=False),
    "Ridge, no trend, predict change": dict(use_trend=False, predict_change=True),
}


# ---------- 2. FORECASTING FUNCTIONS ----------
def weekly_orders(orders, start=START, end=END):
    d = orders.copy()
    d["ts"] = pd.to_datetime(d["order_purchase_timestamp"], errors="coerce")
    d = d.dropna(subset=["ts"])
    d = d[~d["order_status"].isin(["canceled", "unavailable"])]
    d = d[(d.ts >= start) & (d.ts <= pd.Timestamp(end) + pd.Timedelta(days=1))]
    w = d.set_index("ts").resample("W-SUN")["order_id"].count()
    return w.iloc[1:-1].rename("orders")          # drop partial first and last weeks


def make_features(w, lags=LAGS, use_trend=True):
    X = pd.concat({f"lag{k}": w.shift(k) for k in range(1, lags + 1)}, axis=1)
    if use_trend:
        X["trend"] = np.arange(len(w))
    return pd.concat([w.rename("y"), X], axis=1).dropna()


def backtest(w, n_test=12, lags=LAGS, use_trend=True, predict_change=False):
    """For each test week, train ONLY on earlier weeks, then predict that week."""
    df = make_features(w, lags, use_trend)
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


def score(actual, predicted):
    err = (actual - predicted).abs()
    return err.mean(), (err / actual).mean() * 100


# ---------- 3. PAGE ----------
st.title("Predictive Analytics")
st.caption("Weekly order forecasting. Each prediction is one week ahead and uses only earlier weeks.")
st.divider()
st.subheader("Databricks Forecast Results")

if st.button("Load Predictions from Databricks"):
    try:
        predictions = load_gold_table("gold_weekly_predictions")
        metrics = load_gold_table("gold_forecast_metrics")

        st.success("Forecast results loaded from Databricks.")

        st.write("Weekly Predictions")
        st.dataframe(predictions, width="stretch")

        st.write("Forecast Model Performance")
        st.dataframe(metrics, width="stretch")

    except Exception as e:
        st.error(f"Databricks loading failed: {e}")

@st.cache_data
def run(n_test):
    w = weekly_orders(load_dataset("olist_orders_dataset.csv"))
    return w, {name: backtest(w, n_test, **kw) for name, kw in VARIANTS.items()}


n_test = st.slider("Weeks used for testing", 8, 16, 12)
try:
    weekly, results = run(n_test)
except Exception as e:
    st.error(f"Could not prepare the forecast: {e}")
    st.stop()

if len(weekly) < 30:
    st.error("Too few complete weeks for a reliable test.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Historical weeks", len(weekly))
c2.metric("Orders in these weeks", f"{int(weekly.sum()):,}")
c3.metric("Test weeks", n_test)

# comparison of all methods
base = next(iter(results.values()))
table = {name: score(bt.actual, bt.model) for name, bt in results.items()}
table["Same as last week"] = score(base.actual, base.last_week)
table["4-week average"] = score(base.actual, base.avg_4_weeks)
scores = pd.DataFrame(table, index=["MAE (orders)", "MAPE (%)"]).T.round(1)

st.subheader("Model comparison")
st.dataframe(scores)

best_model = scores.loc[list(VARIANTS), "MAE (orders)"].idxmin()
best_simple = scores.loc[["Same as last week", "4-week average"], "MAE (orders)"].min()
if scores.loc[best_model, "MAE (orders)"] < best_simple:
    st.success(f"'{best_model}' beat both simple methods on these test weeks.")
else:
    st.warning("No model beat the simple methods on these test weeks. Report this honestly.")
st.caption("All variants are shown. Picking the best on the same test weeks can look better than it is.")

# actual vs predicted
st.subheader("Actual vs predicted orders")
chosen = st.selectbox("Model to display", list(VARIANTS), index=list(VARIANTS).index(best_model))
bt = results[chosen]

fig = go.Figure()
fig.add_scatter(x=bt.index, y=bt.actual, name="Actual", mode="lines+markers", line=dict(color="#2ecc71"))
fig.add_scatter(x=bt.index, y=bt.model, name=chosen, mode="lines+markers", line=dict(color="#ff9f1c"))
fig.add_scatter(x=bt.index, y=bt.last_week, name="Same as last week", mode="lines",
                line=dict(color="#9aa0a6", dash="dot"))
fig.update_layout(title="Actual vs predicted weekly orders", xaxis_title="Week ending",
                  yaxis_title="Orders", hovermode="x unified")
st.plotly_chart(fig)

show = bt.round(0)
show.index = show.index.strftime("%Y-%m-%d")
show.index.name = "Week ending"
st.dataframe(show)
st.download_button("Download test results (CSV)", show.to_csv().encode("utf-8"),
                   "weekly_forecast_test.csv", "text/csv")
st.info("Historical data (2017 to 2018) with limited weeks, so results are estimates, "
        "not guaranteed future demand. A sharp drop in the final weeks may reflect the "
        "dataset ending rather than real demand.")
