import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import plotly.graph_objects as go


sns.set_style(style="whitegrid")  # default style

def plot_sectors(sectors_dict, names, column="Avg_close", currency='USD', freq='D', agg='mean', standardized=False):
    """
    Plots one column for multiple sectors over time with optional resampling.

    Args:
        sectors_dict (dict): Dictionary of sector DataFrames.
        names (list): List of sector names to plot (keys in sectors_dict).
        column (str): Column to plot (e.g., 'Avg_close', 'Avg_return').
        currency (str): Currency unit for price columns (default: 'USD').
        freq (str): Resampling frequency: 'D' (daily), 'W' (weekly), 'ME' (monthly). Default 'D'.
        agg (str): Aggregation method when resampling. Options: 'mean', 'sum'. Default 'mean'.
        standardized (bool): If True, indicate that values are standardized (z-scores).
    """
    
    plt.figure(figsize=(12,6))

    # Choose a distinct color palette based on number of sectors
    palette = sns.color_palette("tab10", n_colors=len(names))  # tab10 works well for 10 distinct colors
    if len(names) > 10:
        palette = sns.color_palette("tab20", n_colors=len(names))  # tab20 for >10 sectors

    for i, name in enumerate(names):
        df = sectors_dict[name].copy()
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        df.set_index('Date', inplace=True)
        
        # Resample if needed
        if freq != 'D':
            if agg == 'mean':
                df_resampled = df[column].resample(freq).mean()
            elif agg == 'sum':
                df_resampled = df[column].resample(freq).sum()
            else:
                raise ValueError("agg must be 'mean' or 'sum'")
        else:
            df_resampled = df[column]
        
        sns.lineplot(x=df_resampled.index, y=df_resampled.values, label=name, color=palette[i], lw=1.5)

    # Clean column name for title
    col_title = column.replace("_", " ").title()
    plt.title(f"{col_title} Over Time for Selected Sectors", fontsize=16)
    plt.xlabel("Date", fontsize=12)
    
    # Y-axis label
    if standardized:
        plt.ylabel(f"{col_title} (Standardized, Z-score)", fontsize=12)
    elif column.lower() in ['open', 'high', 'low', 'close', 'adj close', 'avg close']:
        plt.ylabel(f"{col_title} ({currency})", fontsize=12)
    elif column.lower() in ['return', 'avg_return', 'avg_abs_return']:
        plt.ylabel(f"{col_title} (%)", fontsize=12)
    elif column.lower() in ['volume']:
        plt.ylabel("Volume (shares)", fontsize=12)
    elif column.lower() in ['avg_daily_volatility', 'volatility']:
        plt.ylabel(f"{col_title} (std of returns)", fontsize=12)
    else:
        plt.ylabel(col_title, fontsize=12)
    
    # Styled legend with background box
    plt.legend(title="Sector",frameon=True,facecolor='white',edgecolor='gray',framealpha=0.9,fontsize=10,title_fontsize=11,loc='best')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    return None


def plot_sector_correlation(sector_dfs, sectors, column="Avg_daily_volatility"):
    """
    Plot a correlation heatmap across sectors for a given metric (e.g., Avg_close, Avg_return).

    Parameters
    ----------
    sector_dfs : dict
        Dictionary of DataFrames, one per sector (e.g., {"Technology": df1, "Healthcare": df2, ...}).
    sectors : list
        List of sector names to include in the plot.
    column : str
        Column name to compute correlation on (e.g., "Avg_close", "Avg_return").
    """
    # Build a dataframe with one column per sector
    data = {}
    for sector in sectors:
        df = sector_dfs[sector].copy()
        if 'Date' in df.columns and column in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date').set_index('Date')
            data[sector] = df[column]

    df_corr = pd.DataFrame(data)
    corr_matrix = df_corr.corr()

    # Format column name for the title: remove underscores and capitalize
    column_clean = column.replace("_", " ").title()

    # --- Plot single heatmap ---
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title(f"Correlation Matrix of {column_clean} Across Sectors", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

    return None


def plot_removed_outliers_percentage(outlier_log, df, freq='M'):
    """
    Plot removed outliers over time as a percentage of total rows in the dataset.
    
    Parameters
    ----------
    outlier_log : pd.DataFrame
        Must contain ['Date', 'Outlier_Type']
    df : pd.DataFrame
        Original dataset used to compute percentage
    freq : str
        'M' for monthly, 'Y' for yearly aggregation
    """
    outlier_log = outlier_log.copy()
    outlier_log['Date'] = pd.to_datetime(outlier_log['Date'])
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Aggregate removed outliers by period
    if freq == 'M':
        outlier_log['Period'] = outlier_log['Date'].dt.to_period('M').dt.to_timestamp()
        df['Period'] = df['Date'].dt.to_period('M').dt.to_timestamp()
        xlabel = 'Year'
    elif freq == 'Y':
        outlier_log['Period'] = outlier_log['Date'].dt.year
        df['Period'] = df['Date'].dt.year
        xlabel = 'Year'
    else:
        raise ValueError("freq must be 'M' or 'Y'")
    
    # Count outliers per period
    outlier_counts = outlier_log.groupby('Period').size().reset_index(name='Num_Outliers')
    
    # Count total rows per period
    total_counts = df.groupby('Period').size().reset_index(name='Total_Rows')
    
    # Merge to compute percentage
    merged = pd.merge(outlier_counts, total_counts, on='Period', how='left')
    merged['Pct_Outliers'] = 100 * merged['Num_Outliers'] / merged['Total_Rows']
    
    # --- Plot by type ---
    type_counts = outlier_log.groupby(['Period', 'Outlier_Type']).size().reset_index(name='Num_Outliers')
    type_counts = pd.merge(type_counts, total_counts, on='Period', how='left')
    type_counts['Pct_Outliers'] = 100 * type_counts['Num_Outliers'] / type_counts['Total_Rows']
    
    plt.figure(figsize=(14,5))
    sns.lineplot(data=type_counts, x='Period', y='Pct_Outliers', hue='Outlier_Type', marker='o')
    plt.title(f'Removed Outliers as % of Dataset by Type ({freq}-aggregated)')
    plt.xlabel(xlabel)
    plt.ylabel('Removed Outliers (%)')
    
    if freq == 'M':
        ax = plt.gca()
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    plt.xticks(rotation=45)
    plt.legend(title='Outlier Type')
    plt.show()



def plot_sector_summary_table(sector_dfs, metrics=None, standardize=True, plot=True, cmap="coolwarm"):
    """
    Compute a summary table of sector metrics and optionally plot a heatmap.
    Max drawdown is computed separately.
    """
    if metrics is None:
        metrics = ["Avg_abs_return", "Avg_daily_volatility", "Drawdown"]

    summary_data = {}
    for sector, df in sector_dfs.items():
        row = {}
        for m in metrics:
            if m.lower() == "drawdown":
                row[m] = df["Drawdown"].min()  # max drawdown (most negative)
            else:
                row[m] = df[m].mean()
        summary_data[sector] = row

    summary_df = pd.DataFrame(summary_data).T

    # Standardize metrics across sectors (exclude drawdown)
    if standardize:
        for col in summary_df.columns:
            if "drawdown" not in col.lower():
                mean = summary_df[col].mean()
                std = summary_df[col].std()
                summary_df[col] = (summary_df[col] - mean) / std

    # Plot heatmap
    if plot:
        plt.figure(figsize=(8, len(summary_df)*0.3 + 2))
        sns.heatmap(summary_df, annot=True, fmt=".3f", cmap=cmap,center=0, cbar_kws={'label': 'Standardized across sectors' if standardize else 'Value'})
        plt.title("Sector Summary Statistics over the whole period")
        plt.ylabel("Sector")
        plt.xlabel("Metric")
        plt.tight_layout()
        plt.show()

    return summary_df


def plot_sector_importance_multi(sector_summary, events=None, static=True):
    """
    Plot number of significant connections per sector for multiple events.
    
    Parameters
    ----------
    sector_summary : DataFrame
        Sectors x Events counts of significant pairs.
    events : list of str, optional
        Which events to include. Default = all.
    """
    if events is None:
        events = sector_summary.columns.tolist()

    fig = go.Figure()
    
    for event in events:
        fig.add_trace(go.Bar(x=sector_summary.index, y=sector_summary[event], name=event))

    fig.update_layout(title="Sector Systemic Importance Across Events", xaxis_title="Sector", yaxis_title="Number of Significant Connections",
        barmode="group", template="plotly_white", height=600, width=900)

    if static:
        fig.show(renderer="png")
    else:
        fig.show()