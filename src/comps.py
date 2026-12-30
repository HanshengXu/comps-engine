from sklearn.neighbors import NearestNeighbors

from .config import FEATURES

SHAP_COLS = [f"shap_{f}" for f in FEATURES]


def get_sector_comps(ticker, shap_df, n):
    """Return the n firms in the target's sector whose driver fingerprints are
    closest to the target's. Distance uses SHAP values only, so a peer is chosen
    for what drives its multiple, not for the multiple itself."""
    match = shap_df[shap_df['ticker'] == ticker]
    if match.empty:
        raise ValueError(f"Ticker {ticker} not found (no data or its sector had too few firms).")
    target = match.iloc[0]

    pool = shap_df[(shap_df['sector'] == target['sector']) & (shap_df['ticker'] != ticker)].reset_index(drop=True)
    k = min(n, len(pool))

    # SHAP values share one unit (turns of EV/EBITDA), so no rescaling is needed
    knn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(pool[SHAP_COLS].values)
    distances, idx = knn.kneighbors(target[SHAP_COLS].values.reshape(1, -1).astype(float))

    comps = pool.iloc[idx[0]].copy()
    comps['distance'] = distances[0]
    return comps.sort_values('distance'), target
