import pandas as pd
import numpy as np

def filter_period(dataset, start_year, end_year):
    """
    Filter stock data by year range

    Parameters
    ----------
    dataset : dict[str, pd.DataFrame]
        Dictionary of stock DataFrames (e.g., {'AAPL': df1, 'GOOG': df2, ...})
    start_year : int
        Start year for filtering.
    end_year : int
        End year for filtering.

    Returns
    -------
    dict[str, pd.DataFrame]
        The filtered dataset.
    """
    filtered_data = {}

    for name, df in dataset.items():
        df = df.copy()
        df['Date'] = pd.to_datetime(df['Date'])
        df = df[(df['Date'].dt.year >= start_year) & (df['Date'].dt.year <= end_year)]
        if len(df)>0:
            filtered_data[name] = df
        else:
            print(f'{name} has no data in our period')
    print(f'Number of tickers in our period range: {len(filtered_data)}')
    return filtered_data


def clean_missing(stocks_dict):
    """
    Remove missing values across all stock DataFrames.

    Parameters
    ----------
    stocks_dict : dict[str, pd.DataFrame]
        Dictionary of stock DataFrames (e.g., {"AAPL": df1, "GOOG": df2, ...})
    Returns
    -------
    tuple
        cleaned_stocks : dict[str, pd.DataFrame]
            Dictionary of cleaned stock DataFrames.
    """
    # ---- Cleaning ----
    cleaned_stocks = stocks_dict.copy()
    cleaned_stocks = {name: df for name, df in stocks_dict.items() if not df.isna().any().any()}
    print(f"\nCleaned dataset: {len(cleaned_stocks)} stocks remaining (removed {(len(stocks_dict) - len(cleaned_stocks))} with NaNs)")

    return cleaned_stocks


def filter_stock_outliers(df, verbose=True):
    """
    Robust outlier filtering for stock market data while keeping real crisis events.
    
    Parameters
    ----------
    df : pd.DataFrame
        Must contain ['Date', 'Symbol', 'Sector', 'Open', 'High', 'Low', 'Close', 'Volume', 'return', 'abs return', 'daily volatility']
    verbose : bool
        If True, prints summary of removed outliers.
    
    Returns
    -------
    df_clean : pd.DataFrame
        Cleaned DataFrame.
    outlier_log : pd.DataFrame
        Log of removed outliers with columns ['Date','Symbol','Sector','Outlier_Type','Value'].
    """
    df = df.copy()
    df['orig_index'] = df.index  # save original indices
    df["Date"] = pd.to_datetime(df["Date"])
    outlier_records = []

    # -----------------------------
    # Step 1: Basic sanity filters
    # -----------------------------

    # check negative price
    mask_price_error = (df['Close'] <= 0) | (df['High'] <= 0) | (df['Low'] <= 0)
    # check high < low price
    mask_high_low_error = df['High'] < df['Low']
    # intraday > 200% (very unlikely)
    mask_dv_error = ((df['High'] - df['Low']) / df['Close']) > 2

    mask_basic_error = mask_price_error | mask_high_low_error | mask_dv_error
    df_basic_error = df[mask_basic_error].copy()
    df = df[~mask_basic_error]

    if not df_basic_error.empty:
        df_basic_error = df_basic_error.assign(
            Outlier_Type=np.select(
                [mask_price_error[mask_basic_error],
                 mask_high_low_error[mask_basic_error],
                 mask_dv_error[mask_basic_error]],
                ['Non-positive price','High < Low','Excessive intraday range'],
                default='Other'
            ),
            Value=df_basic_error['Close']
        )
        outlier_records.append(df_basic_error[['Date','Symbol','Sector','Outlier_Type','Value']])

    # -----------------------------
    # Step 2: Return-based outliers
    # -----------------------------

    # Compute robust z-score per stock
    def robust_z(s):
        median_r = s.median()
        mad_r = (s - median_r).abs().median()
        if mad_r == 0:
            mad_r = 1e-9
        return (s - median_r) / (1.4826 * mad_r)

    df['robust_z'] = df.groupby('Symbol')['return'].transform(robust_z)
    mask_return_outlier = df['robust_z'].abs() > 10
    df_return_outliers = df[mask_return_outlier].copy()

    if not df_return_outliers.empty:
        # Count how many stocks in sector spike on the same day
        sector_daily_outliers = (
            df_return_outliers.groupby(['Sector','Date'])['Symbol']
            .count().reset_index(name='Num_Outliers')
        )
        sector_daily_total = (
            df.groupby(['Sector','Date'])['Symbol']
            .count().reset_index(name='Num_Stocks')
        )
        sector_counts = pd.merge(sector_daily_outliers, sector_daily_total, on=['Sector','Date'])
        sector_counts['Keep'] = sector_counts['Num_Outliers'] >= 0.03 * sector_counts['Num_Stocks']

        # Merge Keep info back
        df_return_outliers = pd.merge(
            df_return_outliers,
            sector_counts[['Sector','Date','Keep']],
            on=['Sector','Date'],
            how='left'
        )

        # Only remove isolated spikes
        df_isolated = df_return_outliers[df_return_outliers['Keep'] == False].copy()
        df = df.drop(df_isolated['orig_index'])  # drop using original index

        df_isolated = df_isolated.assign(
            Outlier_Type='Return outlier',
            Value=df_isolated['return']
        )
        outlier_records.append(df_isolated[['Date','Symbol','Sector','Outlier_Type','Value']])

    # -----------------------------
    # Step 3: Finalize
    # -----------------------------

    df = df.drop(columns=['robust_z','orig_index'])

    if outlier_records:
        outlier_log = pd.concat(outlier_records, ignore_index=True)
    else:
        outlier_log = pd.DataFrame(columns=['Date','Symbol','Sector','Outlier_Type','Value'])

    # -----------------------------
    # Step 4: Verbose summary with percentages
    # -----------------------------
    if verbose:
        total_rows = len(df) + len(outlier_log)
        num_removed = len(outlier_log)
        percent_removed = 100 * num_removed / total_rows

        print(f"Removed outliers: {num_removed} rows ({percent_removed:.2f}% of dataset)")

        outlier_summary = outlier_log.groupby('Outlier_Type').size().reset_index(name='Num_Removed')
        outlier_summary['Percentage'] = 100 * outlier_summary['Num_Removed'] / total_rows
        print(outlier_summary)

    return df, outlier_log



def add_columns(df):
    """
    Adds a column for each stock.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing at least ['Symbol', 'Date', 'Close']

    Returns
    -------
    pd.DataFrame
        Original DataFrame with added column.
    """
    df = df.copy()
    df = df.sort_values(["Symbol", "Date"])  # Ensure chronological order
    df['return'] = df.groupby("Symbol")["Close"].pct_change()  # daily % change
    df['return'] = df['return'].replace([np.inf, -np.inf], np.nan)
    df["abs return"] = np.abs(df['return'])  # absolute daily % change
    df["daily volatility"] = (df["High"] - df["Low"]) / (df["Close"] + 1e-6) # Daily volatility proxy: (High - Low) / Open
    df = df.dropna() # drop nan values for first day of each ticker
    return df



def add_sector_info(stocks_dict, symbols_mapping):
    """
    Adds sector info to each stock DataFrame and returns a combined DataFrame.

    Args:
        stocks_dict (dict): Dictionary {symbol: DataFrame}
        symbols_mapping (str): CSV with columns ['Symbol', 'Sector']

    Returns:
        dict: Updated dictionary with 'Sector' column added to each DataFrame
        pd.DataFrame: Combined DataFrame with all stocks, including Sector column
    """
    symbols_meta = symbols_mapping[['Symbol', 'Sector']].dropna()
    symbols_meta = symbols_meta[symbols_meta['Sector'] != "Unknown"]

    # Filter stocks_dict to only include symbols present in the cleaned mapping
    valid_symbols = set(symbols_meta['Symbol'])
    filtered_stocks = {s: df.copy() for s, df in stocks_dict.items() if s in valid_symbols}

    updated_stocks = {}
    all_data = []
    
    for symbol, df in filtered_stocks.items():
        df = df.copy()
        df['Symbol'] = symbol
        df['Sector'] = symbols_meta.loc[symbols_meta['Symbol'] == symbol, 'Sector'].values[0]

        updated_stocks[symbol] = df
        all_data.append(df)
    
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f'Number of tickers left after merge: {len(updated_stocks)}')
    return updated_stocks, combined_df
