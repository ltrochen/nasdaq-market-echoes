from dash import Dash, dcc, html, Output, Input
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from plotly.subplots import make_subplots
from src.scripts.event_metrics import extract_event_windows


def show_rolling_plot(sectors_dfs_metrics_std, EVENTS, static=True):
    """
    Display an interactive rolling metrics plot for sectors.
    Each metric can be selected and rolling window adjusted.
    """

    # --- Parameters ---
    metrics = ["Avg_return", "Avg_abs_return", "Avg_daily_volatility", 'Drawdown']
    events_list = list(EVENTS.keys())
    sectors_list = list(sectors_dfs_metrics_std.keys())
    default_metric = "Avg_abs_return"
    default_window = 30

    if static:
        # --- Static version ---
        rolling_list = []

        for sector, df in sectors_dfs_metrics_std.items():
            df_tmp = df.copy()
            df_tmp['Date'] = pd.to_datetime(df_tmp['Date'])
            df_tmp = df_tmp.sort_values('Date').set_index('Date')
            rolling_series = df_tmp[default_metric].rolling(default_window).mean()
            rolling_list.append(rolling_series)

        combined = pd.concat(rolling_list, axis=1)
        market_avg = combined.mean(axis=1)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=market_avg.index, y=market_avg.values, mode='lines', name='Sector Average', line=dict(color='black', width=2)))

        # Add events
        if EVENTS is not None:
            for event_name, e in EVENTS.items():
                if e["type"] == "point":
                    fig.add_vline(x=e["date"], line=dict(color='red', dash='dash'))
                    fig.add_annotation(x=e["date"], y=1.08, xref="x", yref="paper", text=event_name, showarrow=False, font=dict(color="red", size=12), align="center")
                elif e["type"] == "period":
                    start, end = e["event"]
                    fig.add_vrect(x0=start, x1=end, fillcolor='red', opacity=0.2)
                    fig.add_annotation(x=start, y=1.08, xref="x", yref="paper", text=event_name, showarrow=False, font=dict(color="red", size=12), align="center")

        fig.update_layout(title=f"Rolling {default_metric.replace('_',' ').title()} Across Sectors (Window={default_window})",
            xaxis_title="Date", yaxis_title=f"Standardized {default_metric.replace('_',' ').title()}",
            template='plotly_white', width=1200, height=500)
        fig.show(renderer='png')

    else:
        # --- Initialize Dash ---
        app = Dash(__name__)
        
        app.layout = html.Div([
            html.Div([
                html.Label("Metric"),
                dcc.Dropdown(metrics, metrics[0], id='metric-dropdown', clearable=False),
                
                html.Label("Rolling Window (days)"),
                dcc.Input(id='rolling-window', type='number', value=30, min=1, step=1)
            ], style={'width': '30%', 'display': 'inline-block', 'padding': '10px'}),
            
            dcc.Graph(id='rolling-plot')
        ])

        # --- Callback ---
        @app.callback(
            Output('rolling-plot', 'figure'),
            Input('metric-dropdown', 'value'),
            Input('rolling-window', 'value')
        )
        def update_rolling_plot(selected_metric, rolling_window):
            rolling_list = []
            
            # Compute rolling metric per sector
            for sector, df in sectors_dfs_metrics_std.items():
                df_tmp = df.copy()
                df_tmp['Date'] = pd.to_datetime(df_tmp['Date'])
                df_tmp = df_tmp.sort_values('Date').set_index('Date')
                
                if selected_metric.lower() in ["avg_return", "avg_abs_return", "avg_daily_volatility"]:
                    rolling_series = df_tmp[selected_metric].rolling(rolling_window).mean()
                elif selected_metric.lower() == "drawdown":
                    rolling_series = df_tmp[selected_metric].rolling(rolling_window).min()
                else:
                    raise ValueError("Metric not recognized")
                
                rolling_list.append(rolling_series)
            
            # Combine and average across sectors
            combined = pd.concat(rolling_list, axis=1)
            market_avg = combined.mean(axis=1)
            
            # Create figure
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=market_avg.index, y=market_avg.values, mode='lines', name='Sector Average', line=dict(color='black', width=2)))
            
            # Add events
            if EVENTS is not None:
                for event_name, e in EVENTS.items():
                    if e["type"] == "point":
                        fig.add_vline(x=e["date"], line=dict(color='red', dash='dash'))
                        fig.add_annotation(x=e["date"], y=1.08, xref="x", yref="paper", text=event_name, showarrow=False,
                                        font=dict(color="red", size=12), align="center")
                    elif e["type"] == "period":
                        start, end = e["event"]
                        fig.add_vrect(x0=start, x1=end, fillcolor='red', opacity=0.2)
                        fig.add_annotation(x=start, y=1.08, xref="x", yref="paper", text=event_name, showarrow=False,
                                        font=dict(color="red", size=12), align="center")
            
            # Axis labels
            metric_title = selected_metric.replace("_", " ").title()
            
            if selected_metric.lower() in ["avg_return", "avg_abs_return", "avg_daily_volatility"]:
                y_label = f"Standardized {metric_title}"
            else:
                y_label = metric_title

            fig.update_layout(title=f"Rolling {metric_title} Across Sectors (Window={rolling_window})",
                xaxis_title="Date", yaxis_title=y_label, template='plotly_white')
            
            return fig
        
        # --- Run inline ---
        app.run(mode="inline", width=900, height=500)



def show_relchange_heatmap(event_summary, static=True):
    """
    Display an interactive heatmap of relative changes for sectors per metric.
    Each metric gets its own color scale and text annotations.
    static : bool, default False
        If True, show a static heatmap for the default event.
    """

    # --- Parameters ---
    metrics = ["Avg_return","Avg_abs_return","Avg_daily_volatility"]
    events_list = list(event_summary.keys())
    default_event = events_list[0]

    if static:
        # --- Static plot for default event ---
        sectors_data = event_summary[default_event]

        # Build DataFrame: sectors x metrics
        df_plot = pd.DataFrame({sector: {m: sectors_data[sector]["RelChange"].get(m) for m in metrics} for sector in sectors_data}).T

        sectors = df_plot.index

        fig = make_subplots(
            rows=len(metrics), cols=1,
            shared_xaxes=True, vertical_spacing=0.05,
            row_heights=[1]*len(metrics)
        )

        # Add heatmaps
        for i, metric in enumerate(metrics, start=1):
            z = [df_plot.loc[:, metric].values]  # single row
            fig.add_trace(
                go.Heatmap(z=z, x=sectors, y=[metric], colorscale='RdBu_r', zmid=0, text=[[f"{v:.2f}" for v in df_plot.loc[:, metric].values]],
                    texttemplate="%{text}", textfont={"size":12}, colorbar=dict(title=metric, len=0.3, y=1 - (i-1)*(1/len(metrics)), yanchor='top', x=1.05)),
                row=i, col=1
            )

        fig.update_layout(title=f"Relative Change per Metric - {default_event}", height=200*len(metrics)+100, template='plotly_white', width=1200)
        fig.update_yaxes(showticklabels=True)
        fig.show(renderer='png')

    else:
        # --- Initialize Dash app ---
        app = Dash(__name__)
        # --- Layout ---
        app.layout = html.Div([
            html.Label("Select Event"),
            dcc.Dropdown(events_list, events_list[0], id='event-dropdown-relchange', clearable=False),
            dcc.Graph(id='relchange-heatmap')
        ])

        # --- Callback ---
        @app.callback(
            Output('relchange-heatmap', 'figure'),
            Input('event-dropdown-relchange', 'value')
        )
        def update_relchange_heatmap(selected_event):
            sectors_data = event_summary[selected_event]

            # Build DataFrame: sectors x metrics
            df_plot = pd.DataFrame({sector: {m: sectors_data[sector]["RelChange"].get(m) for m in metrics} for sector in sectors_data}).T

            sectors = df_plot.index

            # Create subplot with one row per metric
            fig = make_subplots(rows=len(metrics), cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[1]*len(metrics))

            # Add heatmaps
            for i, metric in enumerate(metrics, start=1):
                z = [df_plot.loc[:, metric].values]  # single row
                fig.add_trace(
                    go.Heatmap(z=z, x=sectors, y=[metric], colorscale='RdBu_r', zmid=0, text=[[f"{v:.2f}" for v in df_plot.loc[:, metric].values]],
                        texttemplate="%{text}", textfont={"size":12},
                        colorbar=dict(title=metric, len=0.3, y=1 - (i-1)*(1/len(metrics)), yanchor='top', x=1.05)),
                    row=i, col=1
                )

            fig.update_layout(title=f"Relative Change per Metric - {selected_event}", height=200*len(metrics)+100, template='plotly_white')

            # Hide y-axis tick labels (metric name is shown via y argument)
            fig.update_yaxes(showticklabels=True)

            return fig

        # --- Run inline ---
        app.run(mode="inline", width=900, height=300 + 200*len(metrics))



def show_event_metric_plot(sectors_dfs_metrics_std, EVENTS, static=True):
    """
    Interactive plot for sector metrics around events.
    Each metric can be selected and displayed with optional all-sector mean.
    static : bool, default False
        If True, show static plot for default event and metric.
    """

    # --- Define parameters ---
    metrics = ['Avg_return','Avg_abs_return','Avg_daily_volatility', 'Drawdown']
    freq_options = ['D','W','ME']
    sectors = list(sectors_dfs_metrics_std.keys())
    events = list(EVENTS.keys())

    if static:
        # --- Default static parameters ---
        selected_event = 'GFC' if 'GFC' in EVENTS else events[0]
        selected_metric = 'Avg_daily_volatility'
        selected_freq = 'W'  # Weekly
        show_mean = ['show']
        selected_sectors = sectors[-3:]

        windows_order = ['Pre','Event','Post']
        all_sector_vals = []

        # Collect data for selected sectors
        for s, df in sectors_dfs_metrics_std.items():
            if s not in selected_sectors:
                continue
            windows = extract_event_windows(df, EVENTS[selected_event])
            vals = pd.concat([windows[w][['Date', selected_metric]].assign(Window=w) for w in windows_order])
            vals['Sector'] = s
            vals[selected_metric] = pd.to_numeric(vals[selected_metric], errors='coerce')
            vals = vals.dropna(subset=[selected_metric])
            if not vals.empty:
                all_sector_vals.append(vals)

        if not all_sector_vals:
            fig = go.Figure()
        else:
            df_all = pd.concat(all_sector_vals).set_index('Date')
            df_resampled = df_all.groupby('Sector').resample(selected_freq)[selected_metric].mean().reset_index()
            df_mean = df_resampled.groupby('Date')[selected_metric].mean().reset_index()

            fig = go.Figure()

            # All-sector mean
            if 'show' in show_mean:
                fig.add_trace(go.Scatter(x=df_mean['Date'], y=df_mean[selected_metric],
                    mode='lines', line=dict(color='black', width=2), name='All sectors mean'))

            # Individual sectors
            colors = px.colors.qualitative.Plotly
            for i, s in enumerate(selected_sectors):
                if s in df_resampled['Sector'].unique():
                    df_sector = df_resampled[df_resampled['Sector'] == s]
                    fig.add_trace(go.Scatter(
                        x=df_sector['Date'], y=df_sector[selected_metric], mode='lines',
                        line=dict(color=colors[i % len(colors)], dash='dash', width=2), name=s
                    ))

            # Shaded regions
            event_windows = extract_event_windows(df_all.reset_index(), EVENTS[selected_event])
            colors_shade = {'Pre': 'rgba(200,200,255,0.5)', 'Event': 'rgba(255,200,200,0.5)', 'Post': 'rgba(200,255,200,0.5)'}
            for w in windows_order:
                if not event_windows[w].empty:
                    start = event_windows[w]['Date'].min()
                    end = event_windows[w]['Date'].max()
                    fig.add_vrect(x0=start, x1=end, fillcolor=colors_shade[w], opacity=0.3, layer="below", line_width=0)
                    fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(size=10, color=colors_shade[w]), name=w))

            fig.update_layout(
                title=f'{selected_event} - {selected_metric} (freq={selected_freq})', xaxis_title='Date',
                yaxis_title=f'{selected_metric} (standardized, z-score)', template='plotly_white', hovermode='x unified',
                legend=dict(title='Legend', traceorder='normal'), width=1200, height=600)

        fig.show(renderer='png')

    else:
        # --- Initialize Dash app ---
        app = Dash(__name__)
        # --- Layout ---
        app.layout = html.Div([
            html.Div([
                html.Label('Event'),
                dcc.Dropdown(events, events[0], id='event-dropdown', clearable=False),

                html.Label('Metric'),
                dcc.Dropdown(metrics, metrics[0], id='metric-dropdown', clearable=False),

                html.Label('Frequency'),
                dcc.Dropdown(freq_options, freq_options[0], id='freq-dropdown', clearable=False),

                html.Label('Sectors'),
                dcc.Dropdown(sectors, [], id='sector-dropdown', multi=True,
                            placeholder="Select one or more sectors"),

                html.Br(),
                dcc.Checklist(
                    options=[{'label': 'Show All-Sectors Mean', 'value': 'show'}],
                    value=['show'],
                    id='show-mean-checkbox',
                    inline=True,
                    inputStyle={"margin-right": "10px", "margin-left": "10px"}
                )
            ], style={'width':'50%', 'display':'inline-block', 'padding':'10px'}),

            dcc.Graph(id='event-metric-graph')
        ])

        # --- Callback ---
        @app.callback(
            Output('event-metric-graph', 'figure'),
            Input('event-dropdown', 'value'),
            Input('metric-dropdown', 'value'),
            Input('freq-dropdown', 'value'),
            Input('sector-dropdown', 'value'),
            Input('show-mean-checkbox', 'value')
        )
        def update_graph(selected_event, selected_metric, selected_freq, selected_sectors, show_mean):
            windows_order = ['Pre','Event','Post']
            all_sector_vals = []

            # Collect data for all sectors
            for s, df in sectors_dfs_metrics_std.items():
                windows = extract_event_windows(df, EVENTS[selected_event])
                vals = pd.concat([windows[w][['Date', selected_metric]].assign(Window=w) for w in windows_order])
                vals['Sector'] = s
                vals[selected_metric] = pd.to_numeric(vals[selected_metric], errors='coerce')
                vals = vals.dropna(subset=[selected_metric])
                if not vals.empty:
                    all_sector_vals.append(vals)

            if not all_sector_vals:
                return go.Figure()

            df_all = pd.concat(all_sector_vals).set_index('Date')
            df_resampled = df_all.groupby('Sector').resample(selected_freq)[selected_metric].mean().reset_index()
            df_mean = df_resampled.groupby('Date')[selected_metric].mean().reset_index()

            fig = go.Figure()

            # All-sector mean (toggleable)
            if 'show' in show_mean:
                fig.add_trace(go.Scatter(
                    x=df_mean['Date'], y=df_mean[selected_metric],
                    mode='lines', line=dict(color='black', width=2),
                    name='All sectors mean'
                ))

            # Selected sectors
            if selected_sectors:
                colors = px.colors.qualitative.Plotly
                for i, s in enumerate(selected_sectors):
                    if s in df_resampled['Sector'].unique():
                        df_sector = df_resampled[df_resampled['Sector'] == s]
                        fig.add_trace(go.Scatter(x=df_sector['Date'], y=df_sector[selected_metric], mode='lines',
                                                line=dict(color=colors[i % len(colors)], dash='dash', width=2), name=s))

            # Add shaded regions for Pre, Event, Post with legend
            event_windows = extract_event_windows(df_all.reset_index(), EVENTS[selected_event])
            colors_shade = {'Pre': 'rgba(200,200,255,0.5)', 'Event': 'rgba(255,200,200,0.5)', 'Post': 'rgba(200,255,200,0.5)'}
            
            for w in windows_order:
                if not event_windows[w].empty:
                    start = event_windows[w]['Date'].min()
                    end = event_windows[w]['Date'].max()
                    fig.add_vrect(x0=start, x1=end, fillcolor=colors_shade[w], opacity=0.3, layer="below", line_width=0)
                    # Add invisible scatter for legend
                    fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', marker=dict(size=10, color=colors_shade[w]), name=w))

            fig.update_layout(title=f'{selected_event} - {selected_metric} (freq={selected_freq})', xaxis_title='Date',
                            yaxis_title=f'{selected_metric} (standardized, z-score)', template='plotly_white', hovermode='x unified',
                            legend=dict(title='Legend', traceorder='normal'))
            return fig
        
        # --- Run inline ---
        app.run(mode="inline", width=900, height=600)



def show_network_plot(sector_dfs_metrics, EVENTS, static=True):
    """
    Interactive rolling correlation network for sectors.

    Parameters:
        sector_dfs_metrics (dict): {sector_name: DataFrame with metrics}
        EVENTS (dict): Event definitions
        static : bool, default False
            If True, show a static network (GitHub-friendly).
            If False, launch the full interactive Dash app
    """

    # Parameters
    metrics = ["Avg_return", "Avg_abs_return", "Avg_daily_volatility"]
    events_list = list(EVENTS.keys())
    sectors_list = list(sector_dfs_metrics.keys())
    display_freqs = {'Daily': 1, 'Weekly': 7, 'Monthly': 30}

    if static:
        metric = metrics[0]
        event_name = events_list[0]
        event_spec = EVENTS[event_name]

        # Determine display range
        if event_spec['type'] == 'point':
            display_start = event_spec['date'] - pd.Timedelta(days=event_spec['pre_days'])
            display_end = event_spec['date'] + pd.Timedelta(days=event_spec['post_days'])
        else:
            display_start = event_spec['pre'][0]
            display_end = event_spec['post'][1]

        rolling_window = 30

        # --- Prepare rolling data ---
        windows = {}
        for sector, df in sector_dfs_metrics.items():
            df = df.copy()
            df['Date'] = pd.to_datetime(df['Date'])
            start_for_corr = display_start - pd.Timedelta(days=rolling_window - 1)
            df = df[(df['Date'] >= start_for_corr) & (df['Date'] <= display_end)]
            windows[sector] = df[['Date', metric]]

        combined = pd.concat(
            {s: w.set_index('Date')[metric] for s, w in windows.items()},
            axis=1
        )
        combined.columns = combined.columns.get_level_values(0)

        # --- Rolling correlations ---
        rolling_corr = {}
        dates = combined.index
        for i in range(rolling_window - 1, len(dates)):
            window_df = combined.iloc[i - rolling_window + 1:i + 1]
            rolling_corr[dates[i]] = window_df.corr()

        # --- Node positions ---
        G_nodes = nx.Graph()
        G_nodes.add_nodes_from(sectors_list)
        pos = nx.spring_layout(G_nodes, k=0.45, iterations=150, seed=42)

        # --- Pick first date as static snapshot ---
        first_date = sorted(rolling_corr.keys())[0]
        corr_df = rolling_corr[first_date]

        # Build edges
        G = nx.Graph()
        G.add_nodes_from(sectors_list)
        for i, s1 in enumerate(sectors_list):
            for j, s2 in enumerate(sectors_list):
                if i < j:
                    val = corr_df.loc[s1, s2]
                    if np.isnan(val):
                        val = 0.0
                    G.add_edge(s1, s2, weight=abs(val), corr=val)

        # Node sizes
        node_sizes = [
            6 + 6 * sum(0 if np.isnan(edata['weight']) else edata['weight'] for _, _, edata in G.edges(n, data=True))
            for n in G.nodes()
        ]
        node_x, node_y = zip(*[pos[n] for n in G.nodes()])

        # --- Node text positions (match interactive) ---
        node_text_positions = [
            'top center' if pos[n][1] > 0 else 'bottom center'
            for n in G.nodes()
        ]

        node_trace = go.Scatter(
            x=node_x, y=node_y, mode='markers+text', text=list(G.nodes()), textposition=node_text_positions,
            marker=dict(size=node_sizes, color='#1b4f72', line=dict(width=1, color="white")),
            hoverinfo='text'
        )

        # Edges
        edge_traces = []
        cmap = plt.get_cmap('RdBu')
        for u, v, edata in G.edges(data=True):
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            color = mcolors.to_hex(cmap((edata['corr'] + 1) / 2))
            edge_traces.append(go.Scatter(x=[x0, x1], y=[y0, y1], mode='lines',
                                        line=dict(width=2, color=color), hoverinfo='none'))

        # --- Add dummy trace for correlation color scale ---
        colorbar_trace = go.Scatter(x=[None], y=[None], mode="markers",
                marker=dict(colorscale="RdBu", cmin=-1, cmax=1,
                colorbar=dict(title="Correlation", tickvals=[-1,0,1], ticktext=["-1","0","1"]), showscale=True),
                hoverinfo="none")

        fig = go.Figure(data=edge_traces + [node_trace, colorbar_trace])
        fig.update_layout(
            title=f"{event_name} — Sector Correlation Network ({metric})",
            showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False),
            plot_bgcolor='#e0e0e0', margin=dict(t=60, b=60, l=40, r=40), width=1000, height=500)
        fig.show(renderer="png")

    else:
        # Initialize Dash
        app = Dash(__name__)
        # Layout
        app.layout = html.Div([
            html.Label("Select Event"),
            dcc.Dropdown(events_list, events_list[0], id='event-dropdown', clearable=False),

            html.Label("Select Metric"),
            dcc.Dropdown(metrics, metrics[0], id='metric-dropdown', clearable=False),

            html.Label("Display Frequency"),
            dcc.Dropdown(
                options=[{'label': k, 'value': v} for k, v in display_freqs.items()],
                value=1,
                id='display-freq-dropdown',
                clearable=False
            ),

            html.Label("Rolling Window (days)"),
            dcc.Input(id='rolling-window', type='number', value=30, min=1, step=1),

            dcc.Graph(id='network-graph', style={'height': '650px'})
        ])

        # Callback
        @app.callback(
            Output('network-graph', 'figure'),
            Input('event-dropdown', 'value'),
            Input('metric-dropdown', 'value'),
            Input('display-freq-dropdown', 'value'),
            Input('rolling-window', 'value')
        )
        def update_network(selected_event, selected_metric, display_freq, rolling_window):

            # --- Map metrics to meaningful titles ---
            metric_titles = {
                "Avg_return": "Average Daily Return",
                "Avg_abs_return": "Average Absolute Return",
                "Avg_daily_volatility": "Average Daily Volatility",
            }
            
            metric_title = metric_titles.get(selected_metric, selected_metric)

            figure_title = f"{selected_event} — Rolling {rolling_window}-day Sector Correlation Network ({metric_title})"

            event_spec = EVENTS[selected_event]

            # Display range
            if event_spec['type'] == 'point':
                display_start = event_spec['date'] - pd.Timedelta(days=event_spec['pre_days'])
                display_end = event_spec['date'] + pd.Timedelta(days=event_spec['post_days'])
            else:
                display_start = event_spec['pre'][0]
                display_end = event_spec['post'][1]

            # Prepare rolling window data
            windows = {}
            for sector, df in sector_dfs_metrics.items():
                df = df.copy()
                df['Date'] = pd.to_datetime(df['Date'])
                start_for_corr = display_start - pd.Timedelta(days=rolling_window - 1)
                df = df[(df['Date'] >= start_for_corr) & (df['Date'] <= display_end)]
                windows[sector] = df[['Date', selected_metric]]

            combined = pd.concat(
                {s: w.set_index('Date')[selected_metric] for s, w in windows.items()},
                axis=1
            )
            combined.columns = combined.columns.get_level_values(0)

            # Rolling correlations
            rolling_corr = {}
            dates = combined.index
            for i in range(rolling_window - 1, len(dates)):
                window_df = combined.iloc[i - rolling_window + 1:i + 1]
                rolling_corr[dates[i]] = window_df.corr()

            # Network layout (fixed)
            G_nodes = nx.Graph()
            G_nodes.add_nodes_from(sectors_list)
            pos = nx.spring_layout(G_nodes, k=0.45, iterations=150, seed=42)

            node_text_positions = [
                'top center' if pos[n][1] > 0 else 'bottom center'
                for n in G_nodes.nodes()
            ]

            # Build frames
            frames = []
            cmap = plt.get_cmap('RdBu')
            sorted_dates = sorted(rolling_corr.keys())

            for idx, date in enumerate(sorted_dates):

                if idx % display_freq != 0:
                    continue
                if not (display_start <= date <= display_end):
                    continue

                # ----- Period label -----
                if event_spec['type'] == 'point':
                    if date < event_spec['date']:
                        period_label = "Pre-event"
                    elif date > event_spec['date']:
                        period_label = "Post-event"
                    else:
                        period_label = "Event"
                else:
                    if date < event_spec['event'][0]:
                        period_label = "Pre-event"
                    elif date > event_spec['event'][1]:
                        period_label = "Post-event"
                    else:
                        period_label = "Event"

                corr_df = rolling_corr[date]

                G = nx.Graph()
                G.add_nodes_from(sectors_list)

                for i, s1 in enumerate(sectors_list):
                    for j, s2 in enumerate(sectors_list):
                        if i < j:
                            corr_val = corr_df.loc[s1, s2]
                            G.add_edge(s1, s2, weight=abs(corr_val), corr=corr_val)

                node_sizes = [
                    6 + 6 * sum(edata['weight'] for _, _, edata in G.edges(n, data=True))
                    for n in G.nodes()
                ]

                # ----- Edges -----
                edge_traces = []
                for u, v, edata in G.edges(data=True):
                    x0, y0 = pos[u]
                    x1, y1 = pos[v]
                    color = mcolors.to_hex(cmap((edata['corr'] + 1) / 2))
                    edge_traces.append(go.Scatter(
                        x=[x0, x1], y=[y0, y1],
                        mode='lines',
                        line=dict(width=2, color=color),
                        hoverinfo='none'
                    ))

                # ----- Nodes -----
                node_x, node_y = zip(*[pos[n] for n in G_nodes.nodes()])

                node_trace = go.Scatter(x=node_x, y=node_y, mode='markers+text', text=list(G_nodes.nodes()), textposition=node_text_positions,
                                        marker=dict(size=node_sizes, color='#1b4f72', line=dict(width=1, color="white")), hoverinfo='text')

                # ----- Annotation -----
                annotation = dict(text=f"{date.date()} — {period_label}", x=0.5, y=-0.12, xref='paper', yref='paper', showarrow=False, font=dict(size=16))

                frames.append(go.Frame(name=str(date.date()), data=edge_traces + [node_trace], layout=go.Layout(annotations=[annotation])))

            # Base figure
            initial_data = frames[0].data
            colorbar_trace = go.Scatter(x=[None], y=[None], mode="markers",
                marker=dict(colorscale="RdBu", cmin=-1, cmax=1,
                    colorbar=dict(title="Correlation", tickvals=[-1, 0, 1], ticktext=["-1", "0", "1"], len=0.6, y=0.5), showscale=True),
                hoverinfo="none")

            fig = go.Figure(data=list(initial_data) + [colorbar_trace],
                            layout=go.Layout(showlegend=False, xaxis=dict(visible=False), yaxis=dict(visible=False),
                                plot_bgcolor='#e0e0e0', margin=dict(t=60, b=160, l=40, r=40),
                                sliders=[dict(active=0, x=0.05, y=-0.12, len=0.9,
                                        steps=[dict(method='animate', args=[[f.name], dict(mode='immediate',
                                            frame=dict(duration=200, redraw=True))], label=f.name) for f in frames]
                    )],
                    updatemenus=[dict(type="buttons", x=0.0, y=0.05, xanchor="left",
                        buttons=[dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=200), fromcurrent=True)]),
                            dict(label="Pause", method="animate", args=[[None], dict(frame=dict(duration=0), mode='immediate')])]
                    )],

                    title=figure_title
                ),
                frames=frames
            )
            
            return fig

        # --- Run inline ---
        app.run(mode='inline', width=900, height=700)


def show_sector_mean_correlation(df_dict, events_dict, metrics=("Avg_return", "Avg_abs_return", "Avg_daily_volatility"), static=True):
    """
    Display mean sector correlations (pre / event / post) for multiple events and metrics.

    Parameters
    ----------
    df_dict : dict
        Dictionary of {stock_name: DataFrame} containing sector info.
    events_dict : dict
        Dictionary of event definitions.
    metrics : tuple, optional
        Metrics to compute mean correlations for. Default = ("Avg_return", "Avg_abs_return", "Avg_daily_volatility")
    static : bool, optional
        If True, display static figure (PNG) for GitHub. If False, show interactive Dash plot.
    """

    # -------------------------------------------------
    # 1. Pre-compute summaries for all metrics & events
    # -------------------------------------------------
    df_all = pd.concat(df_dict.values())
    sectors = df_all["Sector"].unique()
    event_summary = {m: {} for m in metrics}

    for metric in metrics:
        for event_name, evt in events_dict.items():
            periods = {}

            if evt["type"] == "point":
                date = evt["date"]
                pre_days = evt.get("pre_days", 60)
                post_days = evt.get("post_days", 60)

                periods["pre"] = df_all[
                    (df_all["Date"] >= date - pd.Timedelta(days=pre_days)) &
                    (df_all["Date"] < date)
                ]
                periods["event"] = df_all[df_all["Date"] == date]
                periods["post"] = df_all[
                    (df_all["Date"] > date) &
                    (df_all["Date"] <= date + pd.Timedelta(days=post_days))
                ]

            elif evt["type"] == "period":
                periods["pre"] = df_all[
                    (df_all["Date"] >= evt["pre"][0]) &
                    (df_all["Date"] <= evt["pre"][1])
                ]
                periods["event"] = df_all[
                    (df_all["Date"] >= evt["event"][0]) &
                    (df_all["Date"] <= evt["event"][1])
                ]
                periods["post"] = df_all[
                    (df_all["Date"] >= evt["post"][0]) &
                    (df_all["Date"] <= evt["post"][1])
                ]
            else:
                raise ValueError(f"Unknown event type: {evt['type']}")

            sector_corr = pd.DataFrame(index=sectors, columns=["pre", "event", "post"], dtype=float)

            for period_name, df_period in periods.items():
                if df_period.empty:
                    sector_corr[period_name] = np.nan
                    continue

                pivot = df_period.pivot(index="Date", columns="Sector", values=metric)
                corr_matrix = pivot.corr()

                mean_corrs = corr_matrix.apply(lambda x: x.drop(x.name).mean(), axis=1)
                sector_corr[period_name] = mean_corrs

            event_summary[metric][event_name] = sector_corr

    # -------------------------------------------------
    # 2. Display static or interactive
    # -------------------------------------------------
    if static:
        default_metric = metrics[0]

        # Loop over events for that metric
        for event_name, df in event_summary[default_metric].items():
            fig = go.Figure(go.Heatmap(z=df.values, x=df.columns, y=df.index, colorscale="RdBu_r", zmid=0, text=np.round(df.values, 3),
                texttemplate="%{text}", textfont={"size": 11}, colorbar=dict(title=f"Mean Correlation ({event_name})")))

            fig.update_layout(title=f"Mean Sector Correlation ({default_metric}) - {event_name}", xaxis_title="Period", yaxis_title="Sector",
                template="plotly_white", width=900, height=700)

            # Display static image
            fig.show(renderer="png")

    else:
        app = Dash(__name__)

        app.layout = html.Div([
            html.Div([
                html.Label("Select Event"),
                dcc.Dropdown(
                    list(events_dict.keys()),
                    list(events_dict.keys())[0],
                    id="event-dropdown",
                    clearable=False
                ),
            ], style={"width": "45%", "display": "inline-block"}),

            html.Div([
                html.Label("Select Metric"),
                dcc.Dropdown(
                    list(metrics),
                    metrics[0],
                    id="metric-dropdown",
                    clearable=False
                ),
            ], style={"width": "45%", "display": "inline-block", "marginLeft": "5%"}),

            dcc.Graph(id="sector-mean-corr-heatmap")
        ])

        @app.callback(
            Output("sector-mean-corr-heatmap", "figure"),
            Input("event-dropdown", "value"),
            Input("metric-dropdown", "value")
        )
        def update_heatmap(selected_event, selected_metric):
            df = event_summary[selected_metric][selected_event]

            fig = go.Figure(go.Heatmap(z=df.values, x=df.columns, y=df.index, colorscale="RdBu_r", zmid=0, colorbar=dict(title="Mean Correlation"),
                    text=np.round(df.values, 3), texttemplate="%{text}", textfont={"size": 11},
                    hovertemplate=(
                        "Sector: %{y}<br>"
                        "Period: %{x}<br>"
                        "Mean Corr: %{z:.3f}<extra></extra>"
                    )
                )
            )


            fig.update_layout(title=f"Mean Sector Correlation ({selected_metric}) - {selected_event}", xaxis_title="Period",
                yaxis_title="Sector", template="plotly_white", height=650)

            return fig

        app.run(mode="inline", width=800, height=500)


def interactive_excess_corr_heatmap(results_corr, static=True):
    """
    Create an interactive Dash app to display Δ Excess Corr with stars for multiple events.
    Includes baseline correlation in the hover tooltip.
    
    Parameters
    ----------
    results_corr : dict
        Dictionary of event_name -> DataFrame (output of analyze_events_with_summary)
        static : bool, default True
        If True, shows a static snapshot of the heatmap (visible on GitHub).
        If False, launches the full interactive Dash app.
    """
    events_list = list(results_corr.keys())

    if static:
        # Display each event as a separate static plot
        for event_name in events_list:
            df_event = results_corr[event_name]
            sectors = sorted(set(df_event["Sector A"]) | set(df_event["Sector B"]))
            z = pd.DataFrame(np.nan, index=sectors, columns=sectors)
            text = pd.DataFrame("", index=sectors, columns=sectors)

            for _, row in df_event.iterrows():
                i, j = row["Sector A"], row["Sector B"]
                delta_val = row["Δ Excess Corr"]
                p = row["p-value"]

                star = ""
                if p < 0.01:
                    star = "**"
                elif p < 0.05:
                    star = "*"

                label = f"{delta_val:.2f}{star}"
                z.loc[i, j] = delta_val
                z.loc[j, i] = delta_val
                text.loc[i, j] = label
                text.loc[j, i] = label

            fig = go.Figure(go.Heatmap(z=z.values, x=z.columns, y=z.index, colorscale="RdBu_r", zmid=0, text=text.values,
                texttemplate="%{text}", textfont={"size": 11}, colorbar=dict(title="Δ Excess Corr")))

            fig.update_layout(title=f"Excess Correlation (Significant Pairs) - {event_name}", template="plotly_white",
                width=900, height=800,
                annotations=[dict(
                    text="* p < 0.05 &nbsp;&nbsp; ** p < 0.01", x=1.02, y=1.05, xref="paper", yref="paper", showarrow=False, font=dict(size=12))]
            )

            # Display static image
            fig.show(renderer="png")
    
    else:
        app = Dash(__name__)

        app.layout = html.Div([
            html.Div([
                html.Label("Select Event:"),
                dcc.Dropdown(
                    options=[{"label": e, "value": e} for e in events_list],
                    value=events_list[0],
                    id="event-dropdown",
                    clearable=False
                )
            ], style={"width": "40%", "margin-bottom": "20px"}),

            dcc.Graph(id="heatmap-graph")
        ])

        @app.callback(
            Output("heatmap-graph", "figure"),
            Input("event-dropdown", "value")
        )
        def update_heatmap(selected_event):
            df_event = results_corr[selected_event]
            sectors = sorted(set(df_event["Sector A"]) | set(df_event["Sector B"]))
            z = pd.DataFrame(np.nan, index=sectors, columns=sectors)
            text = pd.DataFrame("", index=sectors, columns=sectors)
            hover_text = pd.DataFrame("", index=sectors, columns=sectors)

            for _, row in df_event.iterrows():
                i, j = row["Sector A"], row["Sector B"]
                delta_val = row["Δ Excess Corr"]
                baseline_val = row["Corr_baseline"]
                p = row["p-value"]

                # Stars for significance
                star = ""
                if p < 0.01:
                    star = "**"
                elif p < 0.05:
                    star = "*"

                label = f"{delta_val:.2f}{star}"
                z.loc[i, j] = delta_val
                z.loc[j, i] = delta_val
                text.loc[i, j] = label
                text.loc[j, i] = label

                hover_text.loc[i, j] = (
                    f"Sector A: {i}<br>"
                    f"Sector B: {j}<br>"
                    f"Baseline Corr: {baseline_val:.2f}<br>"
                    f"Δ Excess Corr: {delta_val:.2f}{star}<br>"
                    f"p-value: {p:.3f}"
                )
                hover_text.loc[j, i] = hover_text.loc[i, j]

            fig = go.Figure(go.Heatmap(z=z.values, x=z.columns, y=z.index, colorscale="RdBu_r", zmid=0, text=text.values,
                    texttemplate="%{text}", textfont={"size": 11}, hovertext=hover_text.values, hoverinfo="text", colorbar=dict(title="Δ Excess Corr")))

            fig.update_layout(title=f"Excess Correlation (Significant Pairs) - {selected_event}", template="plotly_white", height=650,
                annotations=[dict(text="* p < 0.05 &nbsp;&nbsp; ** p < 0.01", x=1.02, y=1.05, xref="paper", yref="paper", showarrow=False, font=dict(size=12))]
            )

            return fig

        app.run(mode="inline", width=600, height=650)
