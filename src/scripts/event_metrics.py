import pandas as pd

def extract_event_windows(df, event_spec):
    """
    Extract Pre, Event, Post windows from a sector DataFrame based on event specification.
    Handles point events on non-trading days by choosing nearest available date.

    Args:
        df (pd.DataFrame): Sector DataFrame with 'Date' column as datetime.
        event_spec (dict): Event dictionary with keys:
            - type: 'point' or 'period'
            - date (if point)
            - pre_days / post_days (if point)
            - event / pre / post tuples (if period)

    Returns:
        dict: {"Pre": df, "Event": df, "Post": df}
    """
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')

    windows = {"Pre": pd.DataFrame(), "Event": pd.DataFrame(), "Post": pd.DataFrame()}

    if event_spec["type"] == "point":
        event_date = pd.Timestamp(event_spec["date"])
        pre_start = event_date - pd.Timedelta(days=event_spec.get("pre_days", 30))
        pre_end = event_date - pd.Timedelta(days=1)
        post_start = event_date + pd.Timedelta(days=1)
        post_end = event_date + pd.Timedelta(days=event_spec.get("post_days", 30))

        # Pre window
        windows["Pre"] = df[(df["Date"] >= pre_start) & (df["Date"] <= pre_end)]

        # Event window: try exact date, else nearest previous, else nearest after
        event_window = df[df["Date"] == event_date]
        if event_window.empty:
            event_window = df[df["Date"] < event_date].tail(1)
            if event_window.empty:
                event_window = df[df["Date"] > event_date].head(1)
        windows["Event"] = event_window

        # Post window
        windows["Post"] = df[(df["Date"] >= post_start) & (df["Date"] <= post_end)]

    elif event_spec["type"] == "period":
        pre_start, pre_end = event_spec["pre"]
        event_start, event_end = event_spec["event"]
        post_start, post_end = event_spec["post"]

        windows["Pre"] = df[(df["Date"] >= pre_start) & (df["Date"] <= pre_end)]
        windows["Event"] = df[(df["Date"] >= event_start) & (df["Date"] <= event_end)]
        windows["Post"] = df[(df["Date"] >= post_start) & (df["Date"] <= post_end)]

    return windows


def compute_event_summary(sector_dfs, EVENTS, metrics=None, standardize=False):
    """
    Compute event-based metrics for sectors with relative changes and standardized metrics.

    Args:
        sector_dfs (dict): {sector_name: DataFrame}
        EVENTS (dict): Event dictionary
        metrics (list): Metrics to compute (Drawdown will be min). Default: Avg_return, Avg_abs_return, Avg_daily_volatility, Drawdown

    Returns:
        dict: Nested dictionary:
              event_summary[event][sector][window][metric]
              event_summary[event][sector]['RelChange'][metric]  # relative change vs Pre
    """
    if metrics is None:
        metrics = ["Avg_return", "Avg_abs_return", "Avg_daily_volatility", "Drawdown"]

    event_summary = {}

    for event_name, event_spec in EVENTS.items():
        event_summary[event_name] = {}

        for sector, df in sector_dfs.items():
            windows = extract_event_windows(df, event_spec)
            metrics_result = {}

            # --- 1. Compute raw metrics per window ---
            for w_name, w_df in windows.items():
                if w_df is None or w_df.empty:
                    metrics_result[w_name] = {m: None for m in metrics}
                else:
                    metrics_result[w_name] = {}
                    for m in metrics:
                        if m.lower() == "drawdown":
                            metrics_result[w_name][m] = w_df[m].min()
                        else:
                            metrics_result[w_name][m] = w_df[m].mean()

            # --- 2. Compute relative change vs Pre on raw metrics (excluding Drawdown) ---
            pre = metrics_result.get("Pre")
            event_win = metrics_result.get("Event")
            rel_change = {}
            if pre and event_win:
                for m in metrics:
                    if m.lower() != "drawdown":
                        pre_val = pre.get(m)
                        event_val = event_win.get(m)
                        if pre_val is not None and event_val is not None and abs(pre_val) > 1e-9:
                            rel_change[m] = (event_val - pre_val) / abs(pre_val)
                        else:
                            rel_change[m] = None
                    else:
                        rel_change[m] = None
            metrics_result["RelChange"] = rel_change

            event_summary[event_name][sector] = metrics_result

    return event_summary
