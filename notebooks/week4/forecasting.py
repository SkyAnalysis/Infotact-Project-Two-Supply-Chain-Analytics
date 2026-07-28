import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


def baseline_forecast(series, periods=90, window=7):
    """Flat forecast: repeats the last N-day moving average forward."""
    last_ma = series.rolling(window).mean().iloc[-1]
    future_index = pd.date_range(series.index.max() + pd.Timedelta(days=1),
                                  periods=periods, freq="D")
    return pd.Series([last_ma] * periods, index=future_index)


def arima_forecast(series, periods=90, order=(2, 1, 2)):
    from statsmodels.tsa.arima.model import ARIMA
    model = ARIMA(series, order=order)
    fit = model.fit()
    forecast = fit.forecast(steps=periods)
    forecast.index = pd.date_range(series.index.max() + pd.Timedelta(days=1),
                                    periods=periods, freq="D")
    return forecast


def prophet_forecast(series, periods=90, interval_width=0.80):
    """Prophet forecast with a configurable confidence interval width
    (this is what the Streamlit slider controls). Returns a dataframe
    with yhat, yhat_lower, yhat_upper for the forecast horizon only."""
    from prophet import Prophet

    train = series.reset_index()
    train.columns = ["ds", "y"]

    m = Prophet(weekly_seasonality=True, yearly_seasonality=True,
                daily_seasonality=False, interval_width=interval_width)
    m.fit(train)

    future = m.make_future_dataframe(periods=periods)
    forecast = m.predict(future)
    forecast = forecast.set_index("ds").iloc[-periods:]
    return forecast[["yhat", "yhat_lower", "yhat_upper"]]


def evaluate(true, pred, name=""):
    from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
    mask = true != 0
    mape = mean_absolute_percentage_error(true[mask], pred[mask]) * 100
    rmse = np.sqrt(mean_squared_error(true, pred))
    return {"model": name, "mape": round(mape, 2), "rmse": round(rmse, 2)}
