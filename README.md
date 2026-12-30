# Comps Engine: Comparable Companies Chosen by Valuation Drivers

Most comparable-company analysis picks peers by industry label. This engine picks them by
what actually drives each firm's EV/EBITDA, then asks how much that choice changes the answer.

## Question

Do peers chosen by valuation drivers differ from peers chosen by industry classification,
and does the difference move the implied multiple?

## How it works

1. **Universe.** Current S&P 500 constituents and their GICS sectors, with annual
   fundamentals from Nasdaq Data Link (Sharadar SF1, most-recent-year dimension).
2. **Features.** Net leverage ((debt - cash) / EBITDA), capital intensity (assets / revenue),
   size (log revenue), EBITDA margin and one-year revenue growth. EV/EBITDA is the target only.
3. **Model.** One gradient-boosted regression per GICS sector learns how fundamentals map
   to EV/EBITDA. The train/test split is by ticker, so no firm appears in both, and the
   held-out R² is reported with every run.
4. **Fingerprints.** SHAP values break each firm's predicted multiple into the contribution
   of each feature, measured in turns of EV/EBITDA. Each firm gets one fingerprint, from its
   most recent fiscal year.
5. **Comps.** A target's peers are its nearest neighbors in SHAP space within its sector
   (Euclidean distance). EV/EBITDA itself is excluded from the distance, so a peer is chosen
   for what drives its multiple, not for the multiple.
6. **Output.** A comps table with each peer's distance and raw metrics, the median and range
   of peer EV/EBITDA, and the sector model's held-out R².

## Usage

```bash
pip install -r requirements.txt
export NASDAQ_DATA_LINK_API_KEY="your_key_here"   # Sharadar SF1 access required
python run.py CAT        # 5 comps for Caterpillar
python run.py CAT -n 8   # 8 comps
```

The first run downloads fundamentals and caches them in `data/raw_financials.csv`; later runs
read the cache. Results are also written to `<TICKER>_comps.csv`.

## Results

An earlier run (December 2025) found that driver-based peer sets shared only about 40 percent
of their names with standard industry peer sets, and that switching to them moved the implied
EV/EBITDA by a median of 2.1x.

Those figures came from the code before the December 2026 fixes listed below, two of which
change how peers are selected. They are being re-run on the corrected pipeline and will be
updated here.

## Limitations

- **Survivorship.** The universe is today's S&P 500, so earlier years leave out firms that
  have since left the index.
- **Small samples.** Each sector model trains on a few dozen firms, so gradient boosting can
  overfit. The held-out R² is the check on that.
- **Description, not mispricing.** The engine shows that driver-based and label-based peers
  differ. It does not test whether markets misprice the gap. A natural next test is whether
  firms trading far from their driver peers' median multiple move toward it over the
  following year.
- **Sector boundary.** Comps are drawn within a GICS sector, so cross-sector look-alikes, such
  as an asset-light industrial with software-like economics, are not considered.

## Repository structure

```
comps-engine/
├── run.py            command-line entry point
├── requirements.txt
└── src/
    ├── config.py     features, target and settings
    ├── ingest.py     S&P 500 list and Sharadar SF1 download, cached locally
    ├── features.py   intrinsic features
    ├── train.py      sector models, split by ticker, held-out R²
    ├── explain.py    SHAP fingerprints
    └── comps.py      nearest neighbors in SHAP space
```

## Changelog

**December 2026**

- Fixed net leverage, which was computed as debt - (cash / EBITDA) instead of
  (debt - cash) / EBITDA.
- Removed EV/EBITDA from the peer-selection distance. Peers are now matched on SHAP values only.
- Every sector now gets a model. One-hot encoding with `drop_first=True` had silently dropped
  the first sector.
- The train/test split is now by ticker, and each run reports held-out R².
- Every firm now gets a fingerprint, one per firm at its latest fiscal year. Previously only
  training rows did, so test-set tickers could not be queried.
- Revenue growth for a firm's first year is now treated as missing rather than zero.
- Fixed the command line, which failed on start, and the comps table now shows raw metrics
  instead of unlabeled SHAP values.
- Renamed `src/_init_.py` to `src/__init__.py`.

## Data access

This project uses Nasdaq Data Link (Sharadar SF1), which requires a subscription. Set
`NASDAQ_DATA_LINK_API_KEY` before running; the key is read from the environment and never
stored in the repository.
