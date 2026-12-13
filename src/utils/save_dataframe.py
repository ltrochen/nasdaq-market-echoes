import os

def save_dataframe_csv(df, filename, folder="data", index=False):
    """
    Saves a DataFrame to a CSV file in a specified folder.
    
    Args:
        df (pd.DataFrame): The DataFrame to save.
        filename (str): Name of the CSV file.
        folder (str): Folder path where to save the CSV. Default is "data".
        index (bool): Whether to save the index. Default is False.
    
    Returns:
        None
    """
    # Ensure folder exists
    os.makedirs(folder, exist_ok=True)
    
    # Build full file path
    file_path = os.path.join(folder, filename)
    
    # Save DataFrame to CSV
    df.to_csv(file_path, index=index)
    print(f"DataFrame saved to {file_path}")
    return None


def save_dict_of_dataframes(dfs_dict, folder="data/sector_data", index=False):
    """
    Saves each DataFrame in a dictionary to a separate CSV file.
    
    Args:
        dfs_dict (dict[str, pd.DataFrame]): Dictionary of DataFrames, 
            e.g. {'Technology': df1, 'Healthcare': df2}
        folder (str): Folder where CSVs will be saved. Default: "data/sector_data"
        index (bool): Whether to include the DataFrame index in the CSV. Default: False.
    """
    os.makedirs(folder, exist_ok=True)  # Ensure output folder exists
    
    for name, df in dfs_dict.items():
        # Clean the name to be safe for filenames
        safe_name = name.replace("/", "_").replace("\\", "_").replace(" ", "_")
        filename = f"{safe_name}.csv"
        path = os.path.join(folder, filename)
        
        df.to_csv(path, index=index)
    
    print(f"\nAll {len(dfs_dict)} DataFrames saved in '{folder}'.")

