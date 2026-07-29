def forecast_category(series, test_days=90):
    train = series.iloc[:-test_days]
    test = series.iloc[-test_days:]

    # baseline
    last_ma = train.rolling(7).mean().iloc[-1]
    baseline_forecast = pd.Series([last_ma] * len(test), index=test.index)

    # arima
    arima_fit = ARIMA(train, order=(2, 1, 2)).fit()
    arima_forecast = arima_fit.forecast(steps=test_days)
    arima_forecast.index = test.index

    # prophet
    p_train = train.reset_index()
    p_train.columns = ["ds", "y"]
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
    m.fit(p_train)
    future = m.make_future_dataframe(periods=test_days)
    prophet_forecast = m.predict(future).set_index("ds")["yhat"].iloc[-test_days:]
    prophet_forecast.index = test.index

    return test, baseline_forecast, arima_forecast, prophet_forecast

all_results = {}
for cat, d in category_data.items():
    print(f"\n--- {cat} ---")
    test, base, ar, pr = forecast_category(d["units_sold"])
    all_results[cat] = {
        "baseline": evaluate(test, base, "Baseline"),
        "arima": evaluate(test, ar, "ARIMA"),
        "prophet": evaluate(test, pr, "Prophet"),
    }