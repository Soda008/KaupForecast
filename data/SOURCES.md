# Data Sources

All datasets here are real, publicly available data (no synthetic data).

| File | Description | Frequency | Range | Source |
|---|---|---|---|---|
| `airline_passengers.csv` | International airline passengers (thousands), Box & Jenkins | Monthly | 1949–1960 | Course repo `data/` folder |
| `HospitalityEmployees.csv` | Leisure & hospitality employees (thousands) | Monthly | 1990–2018 | Course repo `data/` folder |
| `US_gdp.csv` | U.S. nominal GDP, billions of dollars (FRED series `GDP`) | Quarterly | 1950–2023 | Course repo `data/` folder |
| `FRED_electricity_gas_production_monthly.csv` | Industrial Production: Electric and gas utilities, index 2017=100, not seasonally adjusted | Monthly | 1939–2026 | FRED series [`IPG2211A2N`](https://fred.stlouisfed.org/series/IPG2211A2N) |
| `FRED_retail_sales_monthly.csv` | Advance Retail Sales: Retail trade and food services, millions of dollars, not seasonally adjusted | Monthly | 1992–2026 | FRED series [`RSXFSN`](https://fred.stlouisfed.org/series/RSXFSN) |
| `UCI_bike_sharing_daily.csv` | Capital Bikeshare (Washington, D.C.) daily rental counts with weather; `cnt` = total rentals | Daily | 2011–2012 | [UCI Machine Learning Repository, Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) |

## Download details

- FRED files downloaded 2026-12-02 from `https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES_ID>`. Source: Board of Governors of the Federal Reserve System (electricity) and U.S. Census Bureau (retail), via FRED, Federal Reserve Bank of St. Louis.
- Bike sharing file is `day.csv` from the UCI zip, downloaded 2026-12-02, unmodified. License: CC BY 4.0. Citation required:

  > Fanaee-T, Hadi, and Gama, Joao, "Event labeling combining ensemble detectors and background knowledge", *Progress in Artificial Intelligence* (2013): pp. 1-15, Springer. doi:10.1007/s13748-013-0040-3

## Many-series sample

"Bike Sharing: casual vs registered" is the same `UCI_bike_sharing_daily.csv`, reshaped in the app (not a new file)
into two series: `casual` and `registered` daily rentals. The weather/calendar columns are kept as optional
exogenous features; `cnt` is dropped because it equals casual + registered and would leak the target.
