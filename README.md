# Market Echoes: How NASDAQ Sectors React to Global Crises

![Sector reactions to major crises](figures/main_figure.png)

**EPFL, Applied Data Analysis (ADA), Fall 2025** · Team of 5
**Interactive data story:** https://epfl-ada.github.io/ada-2025-project-missingvalues

## In short
How do major global shocks spread through the stock market? Using 30+ years of daily
NASDAQ prices (1988–2020), we aggregated thousands of stocks into sectors and compared
their reactions to the **Gulf War**, **9/11** and the **2008 Global Financial Crisis**.

## What we did
- Cleaned a large Kaggle dataset of daily NASDAQ prices (~5,600 stocks, 1988–2020), with robust outlier detection
- Mapped stocks to 11 sectors via the Yahoo Finance API and aggregated individual stocks into sector time series
- Computed returns, volatility and drawdowns before, during and after each event
- Measured how **inter-sector correlations** rise during crises, visualised as heatmaps and dynamic networks
- **Tools:** Python, pandas, NumPy, SciPy, Plotly, NetworkX, Jupyter

## Key results
- **2008 hit hardest and longest:** the Global Financial Crisis produced the largest and most persistent
  spike in market activity (figure above), while 9/11 caused a sharp but short-lived shock and the Gulf War
  a moderate, temporary one
- **Resilient vs. sensitive sectors:** Consumer Defensive and Healthcare stayed the most stable;
  Consumer Cyclical, Communication Services, Industrials and Real Estate reacted most strongly
- **Crises synchronise the market:** inter-sector correlations rise sharply during each event, which
  reduces the benefit of diversification; Financial Services and Consumer Defensive act as hubs
- **Energy behaves differently:** it rose after 9/11 and became negatively correlated with other sectors

## My contribution
Structured the analysis notebook, conceptualised and carried out the interpretation of results,
and guided the overall project workflow (see the full team table below).

---

# Full project description

## Abstract
This project studies how major global events affect the NASDAQ stock market by focusing on **market sectors** rather than individual companies. We analyze three well-known historical shocks: the **Gulf War**, the **9/11 terrorist attacks**, and the **Global Financial Crisis**.

Using simple and interpretable indicators such as **returns**, **absolute returns**, **volatility**, **drawdowns**, and **inter-sector correlations**, we examine how different parts of the market react during periods of stress. The goal of this project is to **describe and compare** sector behavior across different types of crises. This event-based approach helps connect financial data with real-world global events in a clear and intuitive way, making the analysis accessible to readers without a financial background.

---

## Research Questions

This project aims to answer the following questions:

1. How do major global events affect **sector-level volatility, return, and drawdowns** in the NASDAQ market?
2. Which sectors appear more sensitive or more resilient during major crises?
3. How quickly do sectors stabilize after each event?
4. Are sector reactions different across the three events considered?
5. How does **correlations between sectors** increase and evolve during periods of market stress?

These questions are explored using descriptive and comparative analysis rather than predictive modeling.

---

## Events Studied

This project focuses on a small set of **predefined and historically significant global events** rather than automatic event detection. The selected events differ in both nature and duration and are non-overlapping in time, allowing us to study a broad range of market stress dynamics while maintaining clarity and interpretability.

The analysis considers the following events:

- **Gulf War (1990–1991)**  
  A geopolitical conflict that introduced prolonged uncertainty, particularly affecting energy and industrial sectors.

- **9/11 Terrorist Attacks (September 11, 2001)**  
  A sudden and unexpected geopolitical shock with immediate and widespread effects on financial markets.

- **Global Financial Crisis (2007–2009)**  
  A systemic financial crisis originating in the financial sector and spreading across the global economy.

These events serve as external reference points to compare sector-level market reactions under different types of stress. For each event, sector behavior is analyzed before, during, and after the event using predefined time windows detailed in the notebook.

---

## Key Market Metrics

To analyze how market sectors react to major global events, we rely on a small set of **simple and intuitive financial indicators**. These metrics capture complementary aspects of market behavior and are widely used to describe performance, risk, and stress dynamics.

- **Returns** measure daily price changes and indicate whether a sector gains or loses value during an event.
- **Absolute returns** capture the magnitude of price movements, regardless of direction, and highlight periods of intense market reactions.
- **Volatility** reflects how strongly prices fluctuate over time and serves as a proxy for market uncertainty.
- **Drawdowns** measure the largest loss from a recent peak and quantify the severity and persistence of market downturns.

Together, these variables provide a clear and comprehensive picture of how market sectors respond to major global shocks.

---

## Data

We use the **NASDAQ Stock Market Dataset (1960–2020)** by *Jackson Crow*, available on  
[Kaggle](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset).

This dataset contains historical daily prices for thousands of NASDAQ-listed **companies** and **funds (ETFs)**. For each asset, it provides the trading date, opening, highest, lowest, and closing prices (adjusted for splits and dividends), as well as the daily traded volume.

A complementary metadata file describes each ticker with attributes such as its full name, listing exchange, market category, financial status, and other identifying information.

### Why This Period
The chosen period reflects the era when modern stock market structure and sector classification became stable. From the early 1990s onward, NASDAQ includes a diverse range of companies, particularly in technology, finance, and healthcare, making sector-level comparisons both representative and meaningful.

### Why Sector-Level Analysis
Analyzing the data at the sector level improves interpretability and reduces complexity. It highlights the collective behavior of economic sectors rather than individual companies. Sector aggregation also significantly reduces dataset size, making data processing and visualization more efficient while preserving key market patterns.

---

## Methods

Our analysis follows a structured workflow, fully documented in the accompanying notebook.

### 1. Data Preprocessing
- **Data loading:** The dataset is loaded, including both price data and metadata files.
- **Asset selection:** The analysis focuses on **stocks only**, excluding ETFs.
- **Temporal filtering:** Data is restricted to the **1988–2020** period.
- **Data cleaning:** Missing values are handled to ensure consistent time series.
- **Sector mapping:** A symbol-to-sector mapping is created using metadata and external sources.
- **Return and volatility computation:** Daily returns and volatility are calculated.
- **Sector aggregation:** Stock-level data is aggregated to produce sector-level time series.

### 2. Event-Based Analysis
Sector behavior is analyzed before, during, and after each event using:
- descriptive statistics on returns, absolute returns, volatility, and drawdowns,
- comparisons across sectors and across events,
- inter-sector correlation analysis to assess market synchronization during crises.

### 3. Visualization and Interpretation
Results are presented using time-series plots, heatmaps, and dynamic correlation networks, and interpreted in relation to the underlying real-world events.

---

## ⚠️ Note on Interactive Plots

The notebook [`results.ipynb`](./results.ipynb) contains interactive Plotly visualizations. By default, plots are rendered as static images for faster loading and GitHub compatibility. 

**We recommend re-running the entire notebook locally** to fully reproduce the analysis. This includes downloading the dataset and regenerating all outputs.

**To enable interactive plots:**
1. Open the notebook locally
2. Set `static = False` in the plotting cells
3. Re-run the cells to see fully interactive visualizations

Alternatively, **all interactive plots are available on our data story website**: [https://epfl-ada.github.io/ada-2025-project-missingvalues](https://epfl-ada.github.io/ada-2025-project-missingvalues)

---

## References
- Dataset and documentation: see Kaggle link above  
- Final notebook: [`results.ipynb`](./results.ipynb)
- Data story: [**https://epfl-ada.github.io/ada-2025-project-missingvalues**](https://epfl-ada.github.io/ada-2025-project-missingvalues)

---

## Contribution of Team Members

| Team Member     | Description of Contribution                                                             |
| --------------- | --------------------------------------------------------------------------------------- |
| Szabina Horvath | Final review and proofreading |
| Luca Meunier    | Dependency cleanup, compatibility fixes, and final proofreading to improve clarity and reproducibility.                    |
| Chengheng Li    | Website architecture and deployment, implementation of interactive visualizations, and data-driven storytelling.  |
| Loïc Trochen    | Structured and organized the Jupyter notebook, conceptualized and performed the analysis of results, and guided the overall project workflow. |
| Dany Montandon | Implemented the code in the Jupyter notebook, wrote functions, processed data, and created plots. |





