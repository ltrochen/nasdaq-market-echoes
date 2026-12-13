import os
import pandas as pd

def load_csv_dataset(base_path='data/data_raw'):
    """
    Loads dataset files from the data_raw directory.

    Parameters
    ----------
    base_path : str
        Path to the folder containing the raw data (relative to the notebook or script location).

    Returns
    -------
    symbols: DataFrame with the main symbols file
    stocks: dict of DataFrames (one per stock CSV)
    """
    # Load the main symbols file
    symbols_path = os.path.join(base_path, "symbols_valid_meta.csv")
    symbols = pd.read_csv(symbols_path)

    # Load all stock CSVs
    stocks_dir = os.path.join(base_path, "stocks")
    stocks = {}

    for file in os.listdir(stocks_dir):
        if file.endswith(".csv"):
            stock_name = os.path.splitext(file)[0]
            stocks[stock_name] = pd.read_csv(os.path.join(stocks_dir, file))

    return symbols, stocks