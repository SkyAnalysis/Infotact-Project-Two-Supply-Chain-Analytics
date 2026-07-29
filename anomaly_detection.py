import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.ensemble import IsolationForest


def zscore_anomalies(series, threshold=3):
    mean = series.mean()
    std = series.std()
    z = (series - mean) / std
    return z.abs() > threshold


def iqr_anomalies(series, multiplier=1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return (series < lower) | (series > upper)


def isoforest_anomalies(series, contamination=0.02):
    model = IsolationForest(contamination=contamination, random_state=42)
    preds = model.fit_predict(series.to_frame())
    return pd.Series(preds == -1, index=series.index)


def residual_anomalies(series, period=7, threshold=3):
    """Detect anomalies on the decomposition residual rather than raw
    values, so expected seasonal spikes (e.g. Black Friday) aren't
    flagged as anomalies."""
    decomp = seasonal_decompose(series, model="additive", period=period)
    resid = decomp.resid.dropna()
    flags = zscore_anomalies(resid, threshold=threshold)
    # reindex back to the full series length; days with no residual (edges) = not flagged
    return flags.reindex(series.index, fill_value=False)


def inventory_anomalies(cat_df, inventory_col="ending_inventory", quantile=0.05):
    """Flag supplier-delay style anomalies that don't show up in sales
    but do show up as inventory draining toward zero."""
    low_inventory = cat_df[inventory_col] < cat_df[inventory_col].quantile(quantile)
    stockout = cat_df.get("stockout_flag", pd.Series(False, index=cat_df.index)).fillna(False)
    return low_inventory | stockout
