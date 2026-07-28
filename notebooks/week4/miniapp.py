import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import prepare_category
from anomaly_detection import residual_anomalies, inventory_anomalies
from forecasting import prophet_forecast
from decomposition import get_decomposition, plot_decomposition

st.set_page_config(page_title="Supply Chain Demand Forecast", layout="wide")

st.title("📦 Supply Chain Demand Forecast & Anomaly Detection")
st.caption("Project Description: This project aims to forecast the demand for products in a supply chain and detect anomalies in historical sales data. The forecasting is done using Facebook Prophet, which captures weekly and yearly seasonality patterns. Anomalies are detected based on residuals and inventory levels.")
st.caption("#### Infotact Data Analytics Internship - Project 2")
st.caption("### Intern: Godwin Thompson")
st.subheader("", divider="grey", help="This Streamlit app allows users to explore historical sales data, forecast future demand, and identify anomalies in the supply chain. Users can filter the historical view by year, quarter, and month, adjust forecast settings, and visualize the results in an interactive chart. The app also provides key performance indicators (KPIs) for the selected period and displays flagged anomalies in a table format.")


@st.cache_data
def load_data():
    df = pd.read_csv("supply_chain_daily_sales.csv", parse_dates=["date"])
    return df


df = load_data()
categories = sorted(df["product_category"].unique())

# ---------------- Sidebar controls ----------------
st.sidebar.header("Controls", divider="grey")

selected_category = st.sidebar.selectbox("Product category", categories)

st.sidebar.subheader("Filter historical view", divider="grey")

year_options = ["All"] + sorted(df["date"].dt.year.unique().tolist())
selected_year = st.sidebar.selectbox("Year", year_options)

quarter_options = ["All", "Q1", "Q2", "Q3", "Q4"]
selected_quarter = st.sidebar.selectbox("Quarter", quarter_options)

month_options = ["All", "January", "February", "March", "April", "May", "June",
                  "July", "August", "September", "October", "November", "December"]
selected_month = st.sidebar.selectbox("Month", month_options)

st.sidebar.subheader("Forecast settings", divider="grey")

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


# ---------------- Apply Year / Quarter / Month filter to the HISTORICAL view ----------------
def filter_by_period(data, year, quarter, month):
    """Filter historical data by year/quarter/month. Does not touch the
    forecast — forecasting always trains on the full history."""
    filtered = data.copy()
    if year != "All":
        filtered = filtered[filtered.index.year == year]
    if quarter != "All":
        q_num = int(quarter[1])  # "Q1" -> 1
        filtered = filtered[filtered.index.quarter == q_num]
    if month != "All":
        filtered = filtered[filtered.index.month_name() == month]
    return filtered


filtered_cat_df = filter_by_period(cat_df, selected_year, selected_quarter, selected_month)

# fallback: if a filter combination returns nothing (e.g. Q1 + December), warn instead of crashing
if filtered_cat_df.empty:
    st.sidebar.warning("No data for that Year/Quarter/Month combination, showing full history instead.")
    filtered_cat_df = cat_df

filtered_series = filtered_cat_df["units_sold"]

# ---------------- Forecast (cached per category + confidence + horizon) ----------------
# NOTE: forecast always trains on the FULL history (cat_df), not the filtered view —
# filtering to one quarter would starve Prophet of the data it needs to learn
# yearly/weekly seasonality.
@st.cache_data
def get_forecast(category, interval_width, periods):
    s = get_category_data(category)["units_sold"]
    return prophet_forecast(s, periods=periods, interval_width=interval_width)


with st.spinner("Generating forecast..."):
    forecast = get_forecast(selected_category, confidence, forecast_horizon)

# ---------------- Anomaly detection (cached per category, then filtered to the selected period) ----------------
@st.cache_data
def get_anomalies(category):
    d = get_category_data(category)
    resid_flags = residual_anomalies(d["units_sold"])
    inv_flags = inventory_anomalies(d)
    combined = resid_flags | inv_flags
    return d[combined]


anomalies = get_anomalies(selected_category)
anomalies_in_period = anomalies[anomalies.index.isin(filtered_cat_df.index)]

# ---------------- Layout: KPIs (reflect the filtered period) ----------------
avg_daily_revenue = (filtered_cat_df["units_sold"] * filtered_cat_df["unit_price"]).mean()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Avg daily units sold (selected period)", f"{filtered_series.mean():.0f}")
col2.metric("Avg daily revenue (selected period)", f"${avg_daily_revenue:,.0f}")
col3.metric(f"Forecasted demand (next {forecast_horizon} days)", f"{forecast['yhat'].sum():.0f} units")
col4.metric("Anomalies flagged (selected period)", len(anomalies_in_period))

# ---------------- Chart ----------------
period_label_parts = [p for p in [
    None if selected_year == "All" else str(selected_year),
    None if selected_quarter == "All" else selected_quarter,
    None if selected_month == "All" else selected_month,
] if p]
period_label = " ".join(period_label_parts) if period_label_parts else "Full History"

st.subheader(f"{selected_category}: {period_label}  Sales & {forecast_horizon}-Day Forecast")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(filtered_cat_df.index, filtered_cat_df["units_sold"],
        label=f"Historical sales ({period_label})", color="steelblue")

# only show the forecast on the chart if the filtered view runs up to the end of history
# (otherwise a forecast tacked onto a filtered-out-of-context Q1 view is misleading)
if filtered_cat_df.index.max() == cat_df.index.max():
    ax.plot(forecast.index, forecast["yhat"], label="Forecast", color="darkorange")
    ax.fill_between(forecast.index, forecast["yhat_lower"], forecast["yhat_upper"],
                     color="darkorange", alpha=0.2, label=f"{int(confidence*100)}% confidence interval")

if show_anomalies and len(anomalies_in_period) > 0:
    ax.scatter(anomalies_in_period.index, anomalies_in_period["units_sold"],
               color="red", marker="x", s=80, zorder=5, label="Flagged anomaly")

ax.set_xlabel("Date")
ax.set_ylabel("Units sold")
ax.legend(loc="upper left")
ax.grid(alpha=0.3)
st.pyplot(fig)


# ---------------- Anomaly table ----------------
if show_anomalies:
    st.subheader(f"Flagged Anomalies {period_label}")
    if len(anomalies_in_period) == 0:
        st.write("No anomalies flagged for this category in the selected period.")
    else:
        display_cols = ["units_sold", "ending_inventory", "is_holiday",
                         "is_promotion", "promotion_name", "stockout_flag"]
        st.dataframe(anomalies_in_period[display_cols].sort_index(ascending=False))

# ---------------- Forecast data table ----------------
with st.expander("View raw forecast data"):
    st.dataframe(forecast)

st.caption(
    "Model: Facebook Prophet (weekly + yearly seasonality), always trained on full history. "
    "Year/Quarter/Month filters affect the historical view and KPIs only, not the forecast itself."
)


# ---------------- Decomposition (all categories, in tabs) ----------------
st.divider()
st.subheader("Time-Series Decomposition — All Categories")
st.caption(
    "Each series broken into Observed, Trend, Seasonal (weekly), and Residual components. "
    "This is what anomaly detection runs against under the hood."
)


@st.cache_data
def get_decomposition_data(category):
    d = get_category_data(category)
    return get_decomposition(d["units_sold"])


tabs = st.tabs(categories)
for tab, cat in zip(tabs, categories):
    with tab:
        decomp_df = get_decomposition_data(cat)
        fig = plot_decomposition(decomp_df, cat)
        st.pyplot(fig)