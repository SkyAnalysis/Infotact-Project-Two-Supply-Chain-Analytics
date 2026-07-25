import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import prepare_category
from anomaly_detection import residual_anomalies, inventory_anomalies
from forecasting import prophet_forecast

st.set_page_config(page_title="Supply Chain Demand Forecast", layout="wide")

st.title("📦 Supply Chain Demand Forecast & Anomaly Detection")
st.caption("### Infotact Data Analytics Internship - Project 2.  Intern: Godwin Thompson", text_alignment="right")


# ---------------- Load data (cached) ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("supply_chain_daily_sales.csv", parse_dates=["date"])
    return df

df = load_data()
categories = sorted(df["product_category"].unique())
months = sorted(df["date"].dt.to_period("M").unique())
days = sorted(df["date"].dt.to_period("D").unique())

#---------------- Sidebar controls ----------------
st.sidebar.header("Controls")

selected_category = st.sidebar.selectbox("Product category", categories)
selected_month = st.sidebar.selectbox("Month", months)
selected_day = st.sidebar.selectbox("Day", days)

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