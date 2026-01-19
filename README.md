# ML Comparable Company Engine (EV/EBITDA + SHAP)

This project builds an comparable-company (“comps”) engine that selects peers based on net leverage, capital intensity, revenue, ebitdamargin, and revevenue growth.

Instead of using a subjectively chosen peer set, the model is able to learn how intrinsic fundamentals map to EV/EBITDA and uses SHAP values to create a per-firm, valuation driver fingerprint. Comparable companies are retrieved using k-nearest neighbors (kNN) similarity in SHAP space, constrained to the same sector

## Function
Given a target ticker, the pipeline:
1. Loads fundamentals and sector metadata
2. Builds intrinsic features (e.g., EBITDA margin, net leverage, size, growth)
3. Trains an industry-conditional regression model to learn the market’s mapping from fundamentals → EV/EBITDA
4. Computes SHAP fingerprints for each firm in the sector
5. Retrieves the most similar firms via kNN distance in SHAP space
6. Outputs a comps table and summary statistics (median / range of EV/EBITDA)

## Repo structure
comps-engine/
├── src/ # core logic
├── notebooks/ # optional demos
├── data/ # raw/processed (not committed if large)
├── run.py # one-command entry point
├── requirements.txt
└── README.md

## Example output (conceptual)
- Ranked comps list with:
  - ticker / company name
  - sector
  - similarity distance
  - EV/EBITDA
  - key drivers (top SHAP contributions)

## Method notes
1. This project expects a processed dataset which should include at minimum: ticker, sector, market_cap, total_debt, cash, revenue, ebitda, and time series fields for revenue growth. By default the SHARADAR/SF1 table is used.
2. EV/EBITDA is used as a training signal and validation output, not as a peer-selection filter.
3. Comparable selection is based on SHAP driver similarity within sector.

## Limitations & Next Steps
1. Predictions need to be tested and scored for improved accuracy
1. Sector-level modeling can be improved with sub-industry classification.
2. Larger datasets can be used with broader time-intervals to allow more information for the model to train on

## Future work
1. Improve dataset and testing for model accuracy
2. Catch potential errors
3. Graphing capabilities
4. Richer features

## API Keys
This project uses Nasdaq Data Link (Sharadar SF1). You must set the following environment variable before running the code:

macOS/Linux: export NASDAQ_DATA_LINK_API_KEY="your_key_here"