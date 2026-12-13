import pandas as pd
import yfinance as yf
from tqdm import tqdm

def build_symbol_sector_mapping():
    """
    Builds a CSV mapping NASDAQ stock symbols to their corresponding sectors using Yahoo Finance.
    Filters out ETFs before processing.

    Expected structure:
         ada-2025-project-missingvalues/
            ├── data/                    ← output folder
            └── src/scripts/sector_mapping.py  ← this script
            ├── data_raw/
            └── symbols_valid_meta.csv   ← input file

    The resulting CSV (symbol_sector_mapping_stocks.csv) will be saved in:
        ada-2025-project-missingvalues/data/

    Returns
    -------
    pd.DataFrame
        DataFrame containing the symbol-sector mapping.
    """

    # Define paths
    input_path = "data/data_raw/symbols_valid_meta.csv"
    output_path = "data/symbol_sector_mapping_stocks.csv"

    print(f"Reading metadata from: {input_path}")

    # Load metadata
    meta = pd.read_csv(input_path)

    # Keep only rows where ETF == "N" → i.e. real company stocks
    stocks_meta = meta[meta["ETF"] == "N"].copy()

    # Extract tickers
    tickers = stocks_meta["Symbol"].unique().tolist()
    print(f"Found {len(tickers)} stock tickers (no ETFs).")

    data = []

    # Fetch sector info for each ticker
    for ticker in tqdm(tickers, desc="Fetching sector info"):
        try:
            info = yf.Ticker(ticker).info
            sector = info.get("sector", "Unknown")
        except Exception:
            sector = "Unknown"
        data.append({"Symbol": ticker, "Sector": sector})

    # Convert to DataFrame
    mapping_df = pd.DataFrame(data)

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save CSV
    mapping_df.to_csv(output_path, index=False)
    print(f"Saved mapping for {len(mapping_df)} stock symbols to {output_path}")

    return mapping_df
