import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def aggregate_by_sector(df):
    """
    Aggregate stock data per sector and date.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns: ['Date', 'Sector', 'Return', 'Volume', 'Symbol', ...]

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary of sector -> aggregated DataFrame with columns:
        ['Date', 'Sector', 'Avg_close', 'Avg_abs_return', 'Avg_daily_volatility', 'Total_volume', 'Num_stocks']
    """

    sector_dfs = {}
    
    # Ensure correct types and sorting
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Sector", "Date"])

    # Loop through sectors
    for sector, group in df.groupby("Sector"):
        agg = (
            group.groupby("Date")
                 .agg(
                     Avg_close=('Close', 'mean'),
                     Avg_return=('return', 'mean'),
                     Avg_abs_return=("abs return", "mean"),
                     Avg_daily_volatility=('daily volatility', 'mean'),
                     Total_Volume=("Volume", "sum"),
                     Num_Stocks=("Symbol", "nunique")
                 )
                 .reset_index()
        )
        agg["Sector"] = sector
        sector_dfs[sector] = agg

    return sector_dfs



def standardize_sector_dict(sector_dict):
    standardized = {}
    numeric_cols = ['Avg_close', 'Avg_return', 'Avg_abs_return', 'Avg_daily_volatility']

    for sector, df in sector_dict.items():
        df = df.copy()
        cols_to_scale = [col for col in numeric_cols if col in df.columns]

        if cols_to_scale:
            # Replace inf with NaN
            df[cols_to_scale] = df[cols_to_scale].replace([np.inf, -np.inf], np.nan)
            # drop NaN
            df[cols_to_scale] = df[cols_to_scale].dropna()
            # Standardize
            scaler = StandardScaler()
            df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

        standardized[sector] = df

    return standardized



def compute_sector_metrics(sector_dfs):
    """
    Compute sector-level drawdown, return index
    
    Parameters:
        sector_dfs (dict): {sector_name: DataFrame}
    
    Returns:
        dict: updated sector_dfs with new computed columns
    """
    for sector, df in sector_dfs.items():

        # --- 1. Return index -------------------------------------------------------
        df["Return_Index"] = (1 + df["Avg_return"]).cumprod()

        # --- 2. Drawdown -----------------------------------------------------------
        df["Rolling_Max"] = df["Return_Index"].cummax()
        df["Drawdown"] = (df["Return_Index"] - df["Rolling_Max"]) / df["Rolling_Max"]

    return sector_dfs
