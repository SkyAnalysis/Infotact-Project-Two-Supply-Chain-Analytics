import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import prepare_category
from anomaly_detection import residual_anomalies, inventory_anomalies
from forecasting import prophet_forecast

st.set_page_config(page_title="Supply Chain Demand Forecast", layout="wide")

st.title("📦 Supply Chain Demand Forecast & Anomaly Detection")
st.caption("#### Infotact Data Analytics Internship - Project 2")
st.caption("### Intern: Godwin Thompson")


# ---------------- Load data (cached) ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("supply_chain_daily_sales.csv", parse_dates=["date"])
    return df

df = load_data()
categories = sorted(df["product_category"].unique())
months = sorted(df["date"].dt.to_period("M").unique())
quarters = sorted(df["date"].dt.to_period("Q").unique())

#---------------- Sidebar controls ----------------
st.sidebar.header("Controls", divider="grey")

selected_category = st.sidebar.selectbox("Product category", categories)
selected_quarter = st.sidebar.selectbox("Quarter", quarters)
selected_month = st.sidebar.selectbox("Month", months) 

confidence = st.sidebar.slider(
    "Forecast confidence interval",
    min_value=50, max_value=99, value=80, step=3,
    help="Wider intervals capture more uncertainty but give a less precise-looking forecast."
) / 100

forecast_horizon = st.sidebar.slider(
    "Forecast horizon (days)", min_value=30, max_value=90, value=90, step=5,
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
def get_forecast(category, interval_width, periods, quarter=None, month=None):
    s = get_category_data(category)["units_sold"]
    return prophet_forecast(s, periods=periods, interval_width=interval_width)


with st.spinner("Generating forecast..."):
    forecast = get_forecast(selected_category, confidence, forecast_horizon, 
                            selected_quarter, selected_month)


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