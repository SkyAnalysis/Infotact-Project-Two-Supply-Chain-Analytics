# save as: preprocessing.py
import pandas as pd

def prepare_category(df, category):
    cat_df = df[df["product_category"] == category].copy()
    cat_df = cat_df.set_index("date").sort_index()

    full_range = pd.date_range(cat_df.index.min(), cat_df.index.max(), freq="D")
    cat_df = cat_df.reindex(full_range)
    cat_df.index.name = "date"

    cols_to_fill = ["units_sold", "unit_price", "starting_inventory",
                    "units_received", "ending_inventory", "warehouse_dispatch_units"]
    cat_df[cols_to_fill] = cat_df[cols_to_fill].interpolate(method="time")

    return cat_df