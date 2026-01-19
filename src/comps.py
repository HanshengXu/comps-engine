import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import shap
from .config import BASE_FEATURES


def get_sector_comps(ticker, shap_df, n):
    filtered = shap_df[shap_df["ticker"] == ticker]
    if len(filtered) == 0:
        raise ValueError(f"Ticker {ticker} not found.")
    row = filtered.iloc[0]
    sector = row["sector"]

    X_pool = shap_df[shap_df['sector'] == sector].reset_index(drop=True)
    X_pool = X_pool[BASE_FEATURES].values

    #Compute knn on SHAP values to compare similarities in feature contributions
    knn = NearestNeighbors(n_neighbors=5, metric="euclidean")
    knn.fit(X_pool)

    X_query = row[BASE_FEATURES].to_numpy().reshape(1,-1)
    distances, neighbors = knn.kneighbors(X_query, n_neighbors=n+1)

    comps = shap_df.iloc[neighbors[0]].copy()
    comps['distance'] = distances[0]
    comps = comps[comps['ticker'] != ticker]
        
    return comps.sort_values('distance')