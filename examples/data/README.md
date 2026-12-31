# Example data

## dexuseu_fred.csv

Daily U.S. dollars per one euro spot exchange rate (noon buying rates in New York), series
`DEXUSEU`, 1999-01-04 to 2026-12-24 (7,016 observations).

- Source: Board of Governors of the Federal Reserve System (US), H.10 Foreign Exchange Rates
  release, via FRED, Federal Reserve Bank of St. Louis.
- Exact URL: <https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXUSEU>
  (series page: <https://fred.stlouisfed.org/series/DEXUSEU>)
- Retrieved: 2026-12-29.
- Citation: FRED asks that this series be cited when used; please keep the citation below with any copy
  of the data.
- Terms: FRED labels this series "Public Domain: Citation Requested". Suggested citation:
  Board of Governors of the Federal Reserve System (US), U.S. Dollars to Euro Spot Exchange
  Rate [DEXUSEU], retrieved from FRED, Federal Reserve Bank of St. Louis;
  https://fred.stlouisfed.org/series/DEXUSEU, 2026-12-29.
  See <https://fred.stlouisfed.org/legal/>.
- Modifications: the only change from the downloaded file is that the 283 rows with no
  observation (U.S. holidays, marked missing in the source) were dropped, and the columns were
  renamed to `date`, `DEXUSEU`.

This file is a fixed snapshot so the notebook is reproducible offline. It is not updated
automatically.
