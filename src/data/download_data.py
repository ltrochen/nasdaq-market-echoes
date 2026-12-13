"""
Download and organize the NASDAQ dataset from Kaggle.

This module provides functionality to download the stock market dataset
from Kaggle and organize it into the project's data structure.
"""

import os
import shutil
from pathlib import Path
from tqdm import tqdm


def download_kaggle_nasdaq(dest_root="data"):
    """
    Download the NASDAQ dataset from Kaggle and organize it into data/data_raw.
    
    This function uses kagglehub to download the dataset and then copies
    the necessary files (stocks folder, etfs folder, and symbols_valid_meta.csv)
    into the project's data/data_raw directory.
    
    Parameters
    ----------
    dest_root : str, optional
        Root directory where data should be stored (default: "data")
        The function will create data/data_raw/ structure
    
    Returns
    -------
    Path
        Path to the organized data_raw directory
        
    """
    try:
        import kagglehub
    except ImportError:
        raise ImportError(
            "kagglehub is required to download data. "
            "Install it with: pip install kagglehub"
        )
    
    # Download the dataset using kagglehub
    print("Downloading dataset from Kaggle...")
    path = kagglehub.dataset_download("jacksoncrow/stock-market-dataset")
    print(f"Path to dataset files: {path}")
    
    # Create destination directory structure
    dest_path = Path(dest_root) / "data_raw"
    dest_path.mkdir(parents=True, exist_ok=True)
    
    source_path = Path(path)
    
    print(f"\nCopying selected contents into {dest_path}...")
    
    # Copy stocks folder
    stocks_src = source_path / "stocks"
    stocks_dst = dest_path / "stocks"
    if stocks_src.exists():
        if stocks_dst.exists():
            shutil.rmtree(stocks_dst)
        
        stocks_dst.mkdir(parents=True, exist_ok=True)
        stock_files = list(stocks_src.glob("*.csv"))
        
        print(f"Copying stocks: ", end="")
        for file in tqdm(stock_files, desc="Copying stocks"):
            shutil.copy2(file, stocks_dst / file.name)
        print(f"Copied directory: stocks ({len(stock_files)} files)")
    
    # Copy etfs folder
    etfs_src = source_path / "etfs"
    etfs_dst = dest_path / "etfs"
    if etfs_src.exists():
        if etfs_dst.exists():
            shutil.rmtree(etfs_dst)
        
        etfs_dst.mkdir(parents=True, exist_ok=True)
        etf_files = list(etfs_src.glob("*.csv"))
        
        print(f"Copying etfs: ", end="")
        for file in tqdm(etf_files, desc="Copying etfs"):
            shutil.copy2(file, etfs_dst / file.name)
        print(f"Copied directory: etfs ({len(etf_files)} files)")
    
    # Copy symbols_valid_meta.csv
    symbols_file = source_path / "symbols_valid_meta.csv"
    if symbols_file.exists():
        shutil.copy2(symbols_file, dest_path / "symbols_valid_meta.csv")
        print("Copied file: symbols_valid_meta.csv")
    
    print(f"\n✓ Dataset successfully organized under: {dest_path.absolute()}")
    
    # Display summary
    print(f"\nContents of data_raw directory:")
    for item in sorted(dest_path.iterdir()):
        if item.is_file():
            print(f"  [FILE] {item.name}")
        elif item.is_dir():
            num_files = len(list(item.glob("*")))
            print(f"  [DIR] {item.name}/ ({num_files} files)")
    
    return dest_path


if __name__ == "__main__":
    # Example usage
    download_kaggle_nasdaq(dest_root="data")
