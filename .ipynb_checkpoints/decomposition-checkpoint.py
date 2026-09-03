import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
import matplotlib.pyplot as plt


def get_decomposition(series, period=7, model="additive"):
    """Run seasonal_decompose and return the trend/seasonal/resid/observed
    pieces as a single dataframe (cache-friendly — plain data, no
    matplotlib objects)."""
    result = seasonal_decompose(series, model=model, period=period)
    return pd.DataFrame({
        "observed": result.observed,
        "trend": result.trend,
        "seasonal": result.seasonal,
        "resid": result.resid,
    })


def plot_decomposition(decomp_df, category):
    """Build a 4-panel trend/seasonal/residual chart from a decomposition
    dataframe (as returned by get_decomposition)."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(decomp_df.index, decomp_df["observed"], color="steelblue")
    axes[0].set_ylabel("Observed")

    axes[1].plot(decomp_df.index, decomp_df["trend"], color="darkorange")
    axes[1].set_ylabel("Trend")

    axes[2].plot(decomp_df.index, decomp_df["seasonal"], color="seagreen")
    axes[2].set_ylabel("Seasonal")

    axes[3].scatter(decomp_df.index, decomp_df["resid"], color="gray", s=8)
    axes[3].axhline(0, color="black", linewidth=0.8)
    axes[3].set_ylabel("Residual")
    axes[3].set_xlabel("Date")

    fig.suptitle(f"{category}: Trend / Seasonal / Residual Decomposition", y=1.01)
    plt.tight_layout()
    return fig
