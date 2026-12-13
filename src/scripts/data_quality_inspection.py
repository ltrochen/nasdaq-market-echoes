import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
import seaborn as sns


def display_dataset_overview(symbols_df, stocks_dict, total_available=5884, sample_stock="AAPL"):
    """
    Display an overview of the loaded stock dataset and symbol metadata, including column types.

    Parameters
    ----------
    symbols_df : pd.DataFrame or None
        The symbols metadata DataFrame (e.g., symbols_raw). Can be None.
    stocks_dict : dict[str, pd.DataFrame]
        Dictionary of stock DataFrames (e.g., {'AAPL': df1, 'GOOG': df2, ...})
    total_available : int, optional
        Total number of available stock files (for coverage percentage). Default is 5884.
    sample_stock : str, optional
        Stock symbol to display a preview of. Default is 'AAPL'.

    Returns
    -------
    None
    """
    # ---- SYMBOLS METADATA ----
    if symbols_df is not None:
        print(f"\nSymbols Metadata:")
        print(f"   • Total symbols: {len(symbols_df):,}")
        print(f"   • Columns: {list(symbols_df.columns)}")
        print(f"   • Column types:")
        print(symbols_df.dtypes)
        print(f"   • Shape: {symbols_df.shape}")
        print(f"\n   First few rows:")
        display(symbols_df.head())
    else:
        print("No symbol metadata provided (symbols_df is None).")

    # ---- STOCK DATA OVERVIEW ----
    print(f"\nStock Data - COMPLETE DATASET:")
    print(f"   • Total stocks loaded: {len(stocks_dict):,}")
    if total_available:
        print(f"   • Coverage: {len(stocks_dict) / total_available * 100:.1f}% of all stock files")

    if stocks_dict:
        total_rows = sum(len(df) for df in stocks_dict.values())
        avg_rows = total_rows / len(stocks_dict)
        min_rows = min(len(df) for df in stocks_dict.values())
        max_rows = max(len(df) for df in stocks_dict.values())

        print(f"\nData Volume:")
        print(f"      • Total data points: {total_rows:,} rows")
        print(f"      • Average rows per stock: {avg_rows:.0f}")
        print(f"      • Min rows: {min_rows:,}")
        print(f"      • Max rows: {max_rows:,}")

        # ---- Sample Stock ----
        if sample_stock in stocks_dict:
            sample_df = stocks_dict[sample_stock]
            print(f"\nSample Stock: {sample_stock}")
            print(f"      • Columns: {list(sample_df.columns)}")
            print(f"      • Column types:")
            print(sample_df.dtypes)
            print(f"      • Date range: {sample_df['Date'].min()} to {sample_df['Date'].max()}")
            print(f"      • Rows: {len(sample_df):,}")
            print(f"\n   Sample data:")
            display(sample_df.head())
        else:
            print(f"Sample stock '{sample_stock}' not found in dataset.")
    else:
        print("No stock data provided (stocks_dict is empty).")
    return None




def analyze_missing(stocks_dict):
    """
    Analyze missing values across all stock DataFrames.

    Parameters
    ----------
    stocks_dict : dict[str, pd.DataFrame]
        Dictionary of stock DataFrames (e.g., {"AAPL": df1, "GOOG": df2, ...})
    """

    missing_data = []

    for stock_name, df in stocks_dict.items():
        total_cells = df.shape[0] * df.shape[1]
        missing_cells = df.isna().sum().sum()
        missing_pct = (missing_cells / total_cells) * 100

        missing_data.append({
            'Stock': stock_name,
            'Total_Rows': df.shape[0],
            'Total_Cells': total_cells,
            'Missing_Cells': missing_cells,
            'Missing_Percentage': missing_pct
        })

    missing_summary = pd.DataFrame(missing_data)
    missing_summary = missing_summary.sort_values('Missing_Percentage', ascending=False)

    # ---- Summary Statistics ----
    print(f"\nOverall Statistics:")
    print(f"Total stocks analyzed: {len(stocks_dict)}")
    print(f"Stocks with missing values: {(missing_summary['Missing_Cells'] > 0).sum()}")
    print(f"Stocks with no missing values: {(missing_summary['Missing_Cells'] == 0).sum()}")
    print(f"Average missing percentage: {missing_summary['Missing_Percentage'].mean():.2f}%")
    print(f"Max missing percentage: {missing_summary['Missing_Percentage'].max():.2f}%")

    print(f"\nTop 10 stocks with most missing values:")
    display(missing_summary[['Stock', 'Total_Rows', 'Missing_Cells', 'Missing_Percentage']].head(10))

    # ---- Visualization ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    missing_pct = missing_summary["Missing_Percentage"]

    # replace zeros with a tiny value for log10 safety
    nonzero_min = missing_pct[missing_pct > 0].min()
    safe_missing_pct = missing_pct.replace(0, nonzero_min / 10)

    log_vals = np.log10(safe_missing_pct)

    # Set ticks manually to show percentages
    xticks = [-4, -3, -2, -1, 0, 1]
    axes[0].set_xticks(xticks)
    axes[0].set_xticklabels([f"{10**x:.3f}%" for x in xticks], rotation=45)

    axes[0].hist(log_vals, bins=40, edgecolor='black', alpha=0.7, color='coral')
    axes[0].set_xlabel('Missing Percentage (%) [log10 scale]', fontsize=12)
    axes[0].set_ylabel('Number of Stocks [log10 scale]', fontsize=12)
    axes[0].set_title('Distribution of Missing Values Across Stocks (log10 scale)', fontsize=14, fontweight='bold')
    axes[0].set_yscale('log')
    axes[0].grid(True, alpha=0.3)

    top_missing = missing_summary.head(15)
    axes[1].barh(range(len(top_missing)), top_missing['Missing_Percentage'], color='coral')
    axes[1].set_yticks(range(len(top_missing)))
    axes[1].set_yticklabels(top_missing['Stock'])
    axes[1].set_xlabel('Missing Percentage (%)', fontsize=12)
    axes[1].set_title('Top 15 Stocks with Most Missing Values', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='x')

    plt.tight_layout()
    plt.show()

    return None


def analyze_correlations(stock_dict):
    """
    Computes average correlations across all stocks and plots a heatmap
    with consistent row and column ordering.

    Args:
        stock_dict (dict): Dictionary of stock DataFrames (each stock a DataFrame)

    Returns:
        pd.DataFrame: Average correlation matrix across all stocks
    """
    numeric_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close']
    corr_matrices = []

    for df in stock_dict.values():
        # Keep only columns that exist in the DataFrame
        cols = [col for col in numeric_cols if col in df.columns]
        df_num = df[cols].copy()
        corr_matrices.append(df_num.corr())
    
    # Average correlations across all stocks
    avg_corr = pd.concat(corr_matrices).groupby(level=0).mean()
    
    # Ensure columns and rows have the same order
    avg_corr = avg_corr.reindex(index=avg_corr.index, columns=avg_corr.index)
    
    # Plot heatmap
    plt.figure(figsize=(8,6))
    sns.heatmap(avg_corr, annot=True, fmt=".2f", cmap='coolwarm')
    plt.title("Average Correlation Matrix Across Stocks")
    plt.show()
    
    return avg_corr


def plot_raw_data_overview(stock_dict, sample_stocks=None, log_global=True):
    """
    Plot close price distributions and time evolution for a chosen sample of stocks,
    plus aggregated global distribution with proper log-binning if enabled.
    """

    sns.set_style("whitegrid")

    # --- Sample view ---
    if sample_stocks:
        available = [s for s in sample_stocks if s in stock_dict]
        if not available:
            raise ValueError("None of the provided sample tickers exist in the stock dictionary.")
        
        fig, axes = plt.subplots(2, len(available), figsize=(5 * len(available), 8))
        fig.suptitle("Selected Stocks - Close Price Distribution and Evolution", fontsize=16, fontweight="bold")

        for i, ticker in enumerate(available):
            df = stock_dict[ticker].copy()
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date')

            # --- Distribution ---
            sns.histplot(df["Close"], bins=40, kde=True, ax=axes[0, i], color='skyblue')
            axes[0, i].set_title(f"{ticker} - Distribution", fontsize=12)
            axes[0, i].set_xlabel("Close Price (USD)")
            axes[0, i].set_ylabel("Occurrences")

            # --- Evolution ---
            axes[1, i].plot(df["Date"], df["Close"], lw=1.3, color='steelblue')
            axes[1, i].set_title(f"{ticker} - Evolution Over Time", fontsize=12)
            axes[1, i].set_xlabel("Date")
            axes[1, i].set_ylabel("Close Price (USD)")
            axes[1, i].set_xlim(df["Date"].min(), df["Date"].max())

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.show()

    # --- Aggregated data ---
    all_data = pd.concat(stock_dict.values(), ignore_index=True)
    all_data["Date"] = pd.to_datetime(all_data["Date"])
    all_data = all_data.sort_values("Date")
    all_data = all_data[all_data["Close"] > 0]  # log-scale requires positive values

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("All Stocks - Global Close Price Overview", fontsize=16, fontweight="bold")

    # --- Global Distribution ---
    close_vals = all_data["Close"]

    if log_global:
        # Log-spaced bins for proper log-scale visualization
        min_v, max_v = close_vals.min(), close_vals.max()
        log_bins = np.logspace(np.log10(min_v), np.log10(max_v), 60)

        sns.histplot(close_vals, bins=log_bins, kde=False, ax=axes[0], color='lightcoral')
        axes[0].set_xscale("log")
        axes[0].set_xlabel("Close Price (USD, log scale)")
    else:
        sns.histplot(close_vals, bins=60, kde=False, ax=axes[0], color='lightcoral')
        axes[0].set_xlabel("Close Price (USD)")

    axes[0].set_title("Global Close Price Distribution", fontsize=12)
    axes[0].set_ylabel("Number of Occurrences")

    # --- Average Close Over Time ---
    avg_close = all_data.groupby("Date")["Close"].median()
    axes[1].plot(avg_close.index, avg_close.values, lw=1.5, color='firebrick')
    axes[1].set_title("Median Close Price Evolution (All Stocks)", fontsize=12)
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Median Close Price (USD)")
    axes[1].set_xlim(avg_close.index.min(), avg_close.index.max())

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

