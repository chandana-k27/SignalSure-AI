
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.data_loader import load_dataset, load_gold_table


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

START = "2017-01-01"
END = "2018-08-31"
LAGS = 4

VARIANTS = {
    "Ridge + trend": {
        "use_trend": True,
        "predict_change": False
    },
    "Ridge, no trend": {
        "use_trend": False,
        "predict_change": False
    },
    "Ridge, no trend, predict change": {
        "use_trend": False,
        "predict_change": True
    }
}


# --------------------------------------------------
# 2. FORECASTING FUNCTIONS
# --------------------------------------------------

def weekly_orders(orders):
    required = ["order_purchase_timestamp", "order_id"]

    missing = [c for c in required if c not in orders.columns]
    if missing:
        raise ValueError(
            f"Orders dataset is missing required columns: {missing}"
        )

    data = orders.copy()

    data["ts"] = pd.to_datetime(
        data["order_purchase_timestamp"],
        errors="coerce"
    )

    data = data.dropna(subset=["ts"])

    if "order_status" in data.columns:
        data = data[
            ~data["order_status"].astype(str).str.lower().isin(
                ["canceled", "unavailable"]
            )
        ]

    data = data[
        (data["ts"] >= START) &
        (data["ts"] < pd.Timestamp(END) + pd.Timedelta(days=1))
    ]

    weekly = (
        data.set_index("ts")
        .resample("W-SUN")["order_id"]
        .count()
    )

    # Remove incomplete first and last weeks.
    weekly = weekly.iloc[1:-1]

    return weekly.rename("orders")


def make_features(weekly, lags=LAGS, use_trend=True):

    features = pd.concat(
        {
            f"lag{k}": weekly.shift(k)
            for k in range(1, lags + 1)
        },
        axis=1
    )

    if use_trend:
        features["trend"] = np.arange(len(weekly))

    result = pd.concat(
        [weekly.rename("y"), features],
        axis=1
    )

    return result.dropna()


def backtest(
    weekly,
    n_test,
    lags=LAGS,
    use_trend=True,
    predict_change=False
):

    data = make_features(weekly, lags, use_trend)

    if len(data) <= n_test:
        raise ValueError("Not enough historical weeks for this test size.")

    columns = [c for c in data.columns if c != "y"]
    lag_columns = [f"lag{k}" for k in range(1, lags + 1)]

    rows = []

    for i in range(len(data) - n_test, len(data)):

        train = data.iloc[:i]
        test = data.iloc[[i]]

        target = (
            train["y"] - train["lag1"]
            if predict_change
            else train["y"]
        )

        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0)
        )

        model.fit(train[columns], target)

        prediction = float(model.predict(test[columns])[0])

        if predict_change:
            prediction += float(test["lag1"].iloc[0])

        rows.append({
            "week_ending": test.index[0],
            "actual": float(test["y"].iloc[0]),
            "model": max(0.0, prediction),
            "last_week": float(test["lag1"].iloc[0]),
            "avg_4_weeks": float(
                test[lag_columns].mean(axis=1).iloc[0]
            )
        })

    return pd.DataFrame(rows).set_index("week_ending")


def score(actual, predicted):

    actual = pd.Series(actual, dtype=float)
    predicted = pd.Series(predicted, dtype=float)

    mae = (actual - predicted).abs().mean()

    # MAPE is calculated only where actual orders are non-zero.
    valid = actual != 0

    if valid.any():
        mape = (
            (actual[valid] - predicted[valid]).abs()
            / actual[valid]
        ).mean() * 100
    else:
        mape = np.nan

    return mae, mape


# --------------------------------------------------
# 3. PAGE HEADER AND DATA SOURCE
# --------------------------------------------------

st.title("Predictive Analytics")

st.caption(
    "Weekly order forecasting. Each prediction is one week ahead "
    "and uses only earlier weeks."
)

st.divider()

previous_source = st.session_state.get(
    "signalsure_active_source",
    "Local CSV"
)

default_index = (
    1 if str(previous_source).lower() == "databricks"
    else 0
)

source = st.radio(
    "Select data source",
    ["Local CSV", "Databricks"],
    index=default_index,
    horizontal=True,
    key="forecast_data_source"
)

st.session_state["signalsure_active_source"] = source


# --------------------------------------------------
# 4. DATABRICKS FORECAST RESULTS
# --------------------------------------------------

if source == "Databricks":

    st.subheader("Databricks Forecast Results")

    try:
        predictions = load_gold_table("gold_weekly_predictions")
        metrics = load_gold_table("gold_forecast_metrics")

        if predictions is None or predictions.empty:
            st.warning("The weekly predictions table is empty.")
        else:
            st.write("Weekly Predictions")
            st.dataframe(
                predictions,
                width="stretch",
                hide_index=True
            )

        if metrics is None or metrics.empty:
            st.warning("The forecast metrics table is empty.")
        else:
            st.write("Forecast Model Performance")
            st.dataframe(
                metrics,
                width="stretch",
                hide_index=True
            )

        st.download_button(
            "Download weekly predictions",
            predictions.to_csv(index=False).encode("utf-8"),
            "weekly_predictions.csv",
            "text/csv",
            disabled=predictions.empty
        )

        st.download_button(
            "Download forecast metrics",
            metrics.to_csv(index=False).encode("utf-8"),
            "forecast_metrics.csv",
            "text/csv",
            disabled=metrics.empty
        )

        st.info(
            "These results are loaded directly from Databricks. "
            "The displayed metrics are the values stored in the Gold table."
        )

    except Exception as e:
        st.error(f"Could not load Databricks forecast results: {e}")

    st.stop()


# --------------------------------------------------
# 5. LOCAL CSV FORECAST
# --------------------------------------------------

st.subheader("Local CSV Forecast")

try:
    orders = load_dataset("olist_orders_dataset.csv")

    if orders is None or orders.empty:
        st.error("The local orders CSV is empty or unavailable.")
        st.stop()

    weekly = weekly_orders(orders)

except Exception as e:
    st.error(f"Could not prepare the forecast: {e}")
    st.stop()


if len(weekly) < 30:
    st.error(
        "Too few complete historical weeks for a reliable forecast test."
    )
    st.stop()


# --------------------------------------------------
# 6. TEST SIZE
# --------------------------------------------------

max_test = min(16, len(weekly) - LAGS - 8)

if max_test < 8:
    st.error("Not enough historical data to run the forecasting test.")
    st.stop()

n_test = st.slider(
    "Weeks used for testing",
    min_value=8,
    max_value=max_test,
    value=min(12, max_test),
    step=1
)


# --------------------------------------------------
# 7. RUN FORECAST MODELS
# --------------------------------------------------

try:
    results = {
        name: backtest(
            weekly,
            n_test,
            **settings
        )
        for name, settings in VARIANTS.items()
    }

except Exception as e:
    st.error(f"Forecast calculation failed: {e}")
    st.stop()


# --------------------------------------------------
# 8. OVERVIEW
# --------------------------------------------------

c1, c2, c3 = st.columns(3)

c1.metric(
    "Historical weeks",
    len(weekly)
)

c2.metric(
    "Orders in historical period",
    f"{int(weekly.sum()):,}"
)

c3.metric(
    "Test weeks",
    n_test
)


# --------------------------------------------------
# 9. MODEL COMPARISON
# --------------------------------------------------

st.subheader("Model Comparison")

base = next(iter(results.values()))

comparison = {
    name: score(result["actual"], result["model"])
    for name, result in results.items()
}

comparison["Same as last week"] = score(
    base["actual"],
    base["last_week"]
)

comparison["4-week average"] = score(
    base["actual"],
    base["avg_4_weeks"]
)

scores = pd.DataFrame(
    comparison,
    index=["MAE (orders)", "MAPE (%)"]
).T.round(2)

st.dataframe(scores, width="stretch")

model_names = list(VARIANTS.keys())

best_model = scores.loc[
    model_names,
    "MAE (orders)"
].idxmin()

simple_scores = scores.loc[
    ["Same as last week", "4-week average"],
    "MAE (orders)"
]

best_simple = simple_scores.min()

if scores.loc[best_model, "MAE (orders)"] < best_simple:
    st.success(
        f"{best_model} performed better than both simple methods "
        "on these test weeks."
    )
else:
    st.warning(
        "No Ridge model performed better than both simple methods "
        "on these test weeks."
    )

st.caption(
    "All model variants are displayed. Selecting the best model "
    "using the same test period can make its performance look better "
    "than it may be on unseen data."
)


# --------------------------------------------------
# 10. ACTUAL VS PREDICTED
# --------------------------------------------------

st.subheader("Actual vs Predicted Weekly Orders")

chosen = st.selectbox(
    "Select forecasting model",
    model_names,
    index=model_names.index(best_model)
)

result = results[chosen]

fig = go.Figure()

fig.add_scatter(
    x=result.index,
    y=result["actual"],
    name="Actual",
    mode="lines+markers"
)

fig.add_scatter(
    x=result.index,
    y=result["model"],
    name=chosen,
    mode="lines+markers"
)

fig.add_scatter(
    x=result.index,
    y=result["last_week"],
    name="Same as last week",
    mode="lines",
    line=dict(dash="dot")
)

fig.update_layout(
    title="Actual vs Predicted Weekly Orders",
    xaxis_title="Week Ending",
    yaxis_title="Number of Orders",
    hovermode="x unified"
)

st.plotly_chart(fig, width="stretch")


# --------------------------------------------------
# 11. TEST RESULTS AND DOWNLOAD
# --------------------------------------------------

st.subheader("Forecast Test Results")

display = result.round(0).copy()

display.index = display.index.strftime("%Y-%m-%d")
display.index.name = "Week Ending"

st.dataframe(
    display,
    width="stretch"
)

st.download_button(
    "Download Test Results (CSV)",
    display.to_csv().encode("utf-8"),
    "weekly_forecast_test.csv",
    "text/csv"
)

st.info(
    "The forecast uses historical Olist data from 2017 to 2018. "
    "The dataset covers a limited period, so predictions are estimates "
    "and are not guaranteed future demand. A sharp drop near the end "
    "may reflect the dataset ending rather than an actual demand decline."
)
