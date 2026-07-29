import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import prepare_category
from anomaly_detection import residual_anomalies, inventory_anomalies
from forecasting import prophet_forecast

st.set_page_config(page_title="Supply Chain Demand Forecast", layout="wide")

st.title("📦 Supply Chain Demand Forecast & Anomaly Detection")
st.caption("Infotact Data Analytics Internship - Project 2")
st.caption("### Intern: Godwin Thompson")


@st.cache_data
def load_data():
    df = pd.read_csv("supply_chain_daily_sales.csv", parse_dates=["date"])
    return df


df = load_data()
categories = sorted(df["product_category"].unique())

# ---------------- Sidebar controls ----------------
st.sidebar.header("Controls")

selected_category = st.sidebar.selectbox("Product category", categories)

confidence = st.sidebar.slider(
    "Forecast confidence interval",
    min_value=50, max_value=99, value=80, step=3,
    help="Wider intervals capture more uncertainty but give a less precise-looking forecast."
) / 100

forecast_horizon = st.sidebar.slider(
    "Forecast horizon (days)", min_value=30, max_value=90, value=90, step=10,
    help = "Allows you to preview shorter or longer forecast windows if neccessary"
)

show_anomalies = st.sidebar.checkbox("Show historical anomalies", value=True)

# ---------------- Data prep (cached per category) ----------------
@st.cache_data
def get_category_data(category):
    return prepare_category(df, category)


cat_df = get_category_data(selected_category)
series = cat_df["units_sold"]

# ---------------- Forecast (cached per category + confidence + horizon) ----------------
@st.cache_data
def get_forecast(category, interval_width, periods):
    s = get_category_data(category)["units_sold"]
    return prophet_forecast(s, periods=periods, interval_width=interval_width)


with st.spinner("Generating forecast..."):
    forecast = get_forecast(selected_category, confidence, forecast_horizon)

# ---------------- Anomaly detection (cached per category) ----------------
@st.cache_data
def get_anomalies(category):
    d = get_category_data(category)
    resid_flags = residual_anomalies(d["units_sold"])
    inv_flags = inventory_anomalies(d)
    combined = resid_flags | inv_flags
    return d[combined]


anomalies = get_anomalies(selected_category)

# ---------------- Layout: KPIs ----------------
avg_daily_revenue = (cat_df["units_sold"] * cat_df["unit_price"]).mean()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Avg daily units sold (history)", f"{series.mean():.0f}")
col2.metric("Avg daily revenue (history)", f"${avg_daily_revenue:,.0f}")
col3.metric("Forecasted demand (next {} days)".format(forecast_horizon),
            f"{forecast['yhat'].sum():,.0f} units")
col4.metric("Anomalies flagged (history)", len(anomalies))

# ---------------- Chart ----------------
st.subheader(f"{selected_category}: Historical Sales & {forecast_horizon} Day Forecast")

fig, ax = plt.subplots(figsize=(12, 5))

# last 120 days of history for context
history_window = series.iloc[-120:]
ax.plot(history_window.index, history_window.values, label="Historical sales", color="steelblue")

# forecast + confidence band
ax.plot(forecast.index, forecast["yhat"], label="Forecast", color="darkorange")
ax.fill_between(forecast.index, forecast["yhat_lower"], forecast["yhat_upper"],
                 color="darkorange", alpha=0.2, label=f"{int(confidence*100)}% confidence interval")

# anomaly markers, restricted to the visible history window
if show_anomalies:
    visible_anomalies = anomalies[anomalies.index >= history_window.index.min()]
    ax.scatter(visible_anomalies.index, visible_anomalies["units_sold"],
               color="red", marker="x", s=80, zorder=5, label="Flagged anomaly")

ax.set_xlabel("Date")
ax.set_ylabel("Units sold")
ax.legend(loc="upper left")
ax.grid(alpha=0.3)
st.pyplot(fig)

# ---------------- Anomaly table ----------------
if show_anomalies:
    st.subheader("Flagged Anomalies Context")
    if len(anomalies) == 0:
        st.write("No anomalies flagged for this category.")
    else:
        display_cols = ["units_sold", "ending_inventory", "is_holiday",
                         "is_promotion", "promotion_name", "stockout_flag"]
        st.dataframe(anomalies[display_cols].sort_index(ascending=False))

# ---------------- Forecast data table ----------------
with st.expander("View raw forecast data"):
    st.dataframe(forecast)

st.caption(
    "Model: Facebook Prophet (weekly + yearly seasonality). "
    "Anomalies detected on decomposition residuals + inventory/stockout signals, "
    "not raw sales alone, see README for why."
)