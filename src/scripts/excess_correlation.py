import pandas as pd
import numpy as np
from itertools import combinations
from sklearn.utils import resample


def to_weekly(df, metric="Avg_return"):
    df_weekly = df.copy()
    df_weekly["Week"] = df_weekly["Date"].dt.to_period("W")
    return df_weekly.groupby(["Week", "Sector"])[metric].mean().reset_index()


def compute_weekly_baseline(df_all, metric="Avg_return"):
    df_weekly = to_weekly(df_all, metric)
    pivot_weekly = df_weekly.pivot(index="Week", columns="Sector", values=metric)
    corr_baseline = pivot_weekly.corr()
    sectors = corr_baseline.columns
    pairs = list(combinations(sectors, 2))
    baseline_dict = { (i, j): corr_baseline.loc[i, j] for i, j in pairs }
    return baseline_dict, pivot_weekly


def excess_corr_analysis_thresholds(df_all, df_event, metric="Avg_return",
                                    n_boot=1000, thresholds=[0.05, 0.01], random_state=None):
    """
    Compute Δ Corr, Δ Excess Corr, p-values, and flags for multiple significance thresholds.
    """
    rng = np.random.default_rng(random_state)
    
    # Baseline
    baseline_dict, pivot_weekly = compute_weekly_baseline(df_all, metric)
    
    # Event correlations (daily)
    pivot_event = df_event.pivot(index="Date", columns="Sector", values=metric)
    corr_event = pivot_event.corr()
    
    sectors = corr_event.columns
    pairs = list(combinations(sectors, 2))
    
    # Δ Corr
    delta_corr = { (i,j): corr_event.loc[i,j] - baseline_dict[(i,j)] for i,j in pairs }
    
    # Median Δ for event
    median_delta = np.median(list(delta_corr.values()))
    
    # Δ Excess Corr
    delta_excess = { pair: delta_corr[pair] - median_delta for pair in pairs }
    
    # Bootstrap test
    boot_results = { pair: [] for pair in pairs }
    for _ in range(n_boot):
        bs_sample = resample(pivot_weekly, replace=True, random_state=rng.integers(1e6))
        corr_bs = bs_sample.corr()
        delta_bs = { (i,j): corr_bs.loc[i,j] - baseline_dict[(i,j)] for i,j in pairs }
        median_bs = np.median(list(delta_bs.values()))
        for pair in pairs:
            boot_results[pair].append(delta_bs[pair] - median_bs)
    
    # Build results table
    rows = []
    for pair in pairs:
        obs = delta_excess[pair]
        boot = np.array(boot_results[pair])
        pval = np.mean(np.abs(boot) >= np.abs(obs))
        
        row = {"Sector A": pair[0], "Sector B": pair[1], "Corr_baseline": baseline_dict[pair], "Corr_event": corr_event.loc[pair[0], pair[1]],
            "Δ Corr": delta_corr[pair], "Δ Excess Corr": obs, "p-value": pval}
        
        # Assign flags for each threshold
        for t in thresholds:
            row[f"Flag_{t}"] = None
            if pval < t:
                row[f"Flag_{t}"] = "↑ strong" if obs > 0 else "↓ breakdown"
        
        # Only keep row if significant for the smallest threshold
        if pval < max(thresholds):
            rows.append(row)
    
    df_result = pd.DataFrame(rows)
    if not df_result.empty:
        df_result = df_result.sort_values("Δ Excess Corr", key=np.abs, ascending=False).reset_index(drop=True)
    
    return df_result


def analyze_events_with_summary(df_dict, events_dict, metric="Avg_return",
                                n_boot=1000, thresholds=[0.05, 0.01], random_state=None):
    """
    Analyze multiple events and print summary:
      - Total number of sector pairs
      - Number of strong and moderate significant pairs per event
      - Number of appearances per sector
    """
    df_all = pd.concat(df_dict.values())
    results = {}
    
    sectors = df_all["Sector"].unique()
    total_pairs = len(list(combinations(sectors, 2)))
    print(f"Total number of sector pairs: {total_pairs}\n")
    
    sector_summary = {event_name: pd.Series(0, index=sectors) for event_name in events_dict.keys()}
    
    for event_name, evt in events_dict.items():
        if evt["type"] == "point":
            date = evt["date"]
            post_days = evt["post_days"]
            df_event_period = df_all[(df_all["Date"] >= date) & (df_all["Date"] <= date + pd.Timedelta(days=post_days))]
        elif evt["type"] == "period":
            df_event_period = df_all[(df_all["Date"] >= evt["event"][0]) & (df_all["Date"] <= evt["event"][1])]
        else:
            raise ValueError("Unknown event type: " + evt["type"])
        
        # Use your previous excess_corr_analysis_thresholds function
        df_event_result = excess_corr_analysis_thresholds(df_all, df_event_period, metric=metric, n_boot=n_boot,
                                                          thresholds=thresholds, random_state=random_state)
        results[event_name] = df_event_result
        
        # Compute counts for strong and moderate significant pairs
        if not df_event_result.empty:
            pvals = df_event_result["p-value"]
            count_strong = (pvals < thresholds[1]).sum()  # p < smallest threshold
            count_moderate = ((pvals >= thresholds[1]) & (pvals < thresholds[0])).sum()  # between thresholds
            print(f"Event '{event_name}': {count_strong} strong (p < {thresholds[1]}) / {count_moderate} moderate ({thresholds[1]} ≤ p < {thresholds[0]}) significant pairs")
            
            # Count appearances of each sector
            sectors_in_event = pd.concat([df_event_result["Sector A"], df_event_result["Sector B"]])
            counts = sectors_in_event.value_counts()
            for sector in counts.index:
                sector_summary[event_name][sector] = counts[sector]
        else:
            print(f"Event '{event_name}': 0 significant pairs")
    
    # Convert sector_summary to a DataFrame for easier visualization
    sector_summary_df = pd.DataFrame(sector_summary).fillna(0).astype(int)
    
    return results, sector_summary_df