
def summarize_sector_mapping(sector_mapping):
    """
    Reads the sector mapping CSV created by `build_symbol_sector_mapping()` and prints key information:
      - Total number of tickers
      - Number and list of known sectors
      - Share of 'Unknown' sector entries

    """
    df = sector_mapping

    # Convert everything in 'Sector' to string to avoid float/NaN sorting issues
    df["Sector"] = df["Sector"].astype(str)

    # Basic stats
    print(f"\nTotal number of tickers: {len(df)}")

    # Known sectors
    known_sectors = df[
        (df["Sector"].notna())
        & (df["Sector"] != "Unknown")
        & (df["Sector"] != "nan")
    ]["Sector"].unique()

    print(f"\nNumber of known sectors: {len(known_sectors)}")
    print("List of sectors:")
    for s in sorted(known_sectors):
        print(f"  - {s}")


    # Unknown sector stats
    unknown_count = ((df["Sector"] == "Unknown") | (df["Sector"] == "nan")).sum()
    unknown_pct = unknown_count / len(df) * 100
    print(f"\nNumber of stocks with unknown sector: {unknown_count}")
    print(f"Percentage unknown: {unknown_pct:.2f}%")

    return None
