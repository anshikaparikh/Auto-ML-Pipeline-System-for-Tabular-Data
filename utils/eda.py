import pandas as pd
import numpy as np

def safe_convert(value):
    if isinstance(value, (np.int64, np.float64)):
        return float(value)
    elif pd.isna(value):
        return None
    else:
        return value
    
    
def basic_eda(df):
    stats_raw = df.describe(include='all')
    stats = {}

    for col in stats_raw.columns:
        stats[col] = {}
        for idx in stats_raw.index:
            val = stats_raw.at[idx, col]
            stats[col][idx] = safe_convert(val)

    report = {
        "Shape (rows, columns)": df.shape,
        "Column Names": df.columns.tolist(),
        "Data Types": df.dtypes.astype(str).to_dict(),
        "Missing Values": df.isnull().sum().to_dict(),
        "Summary Statistics": stats
    }
    return report

