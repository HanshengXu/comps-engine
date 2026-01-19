import numpy as np
import pandas as pd

def add_intrinsic_features(ndf, sector_mapping):
    col = ['ticker', 'dimension', 'datekey', 
      'marketcap','assets', 'revenueusd', 'ebitdamargin',
        'debt', 'ebitda','cashnequsd','evebitda']
    #Computing financial metrics that serve as intrinsic features in ML
    ndf = ndf[col].copy()
    ndf['datekey'] = pd.to_datetime(ndf["datekey"])
    ndf['net_leverage'] = ndf['debt'] - ndf['cashnequsd'] / ndf['ebitda']
    ndf['cap_intensity'] = ndf['assets'] / ndf ['revenueusd']
    ndf['log_marketcap'] = np.log(ndf['marketcap'])
    ndf['log_rev'] = np.log(ndf['revenueusd'])
    ndf['industry'] = ndf['ticker'].map(sector_mapping).fillna(0)
    ndf = ndf.sort_values(["ticker", "datekey"])

    ndf["rev_growth"] = [
    find_revenuegrowth(ndf, idx, 2)
    for idx in ndf.index]

    #Cleaning data and removing values to ensure meaningful metrics
    ndf = pd.get_dummies(ndf, columns=["industry"], drop_first=True, dtype = int)
    ndf = ndf[ndf['evebitda'] > 0]
    ndf = ndf[ndf['revenueusd'] > 0]
    base_features = ['net_leverage','cap_intensity', 'log_marketcap', 'log_rev']
    ndf = ndf.dropna(axis = 0, how = 'any', subset = base_features)

    return ndf


def find_revenuegrowth(df, index, interval):
    row = df.loc[index]
    ticker = row["ticker"]
    date = row["datekey"]
    
    pool = df.loc[
        (df["ticker"] == ticker) & (df["datekey"] <= date),
        "revenueusd"
    ].values[::-1]
    
    if len(pool) < interval:
        return 0.0
    
    growth = (pool[:interval-1] - pool[1:interval]) / pool[1:interval]
    return growth.mean()

def build_sector_groups(ndf):
    #Creating groupings of firms into sectors where each sector maps to a dataframe with all firms and their metrics
    sector_groups = {}
    #Features for later comps summary
    pres_features = ['ticker', 'net_leverage', 'cap_intensity', 'log_rev', 'ebitdamargin', 'rev_growth', 'evebitda']
    #Intrinsic features that exclude EV, market cap, and any valuation multiples to avoid leakage.
    base_features = ['net_leverage', 'cap_intensity', 'log_rev', 'ebitdamargin', 'rev_growth','evebitda']

    industry = [c for c in ndf.columns if c.startswith('industry')]

    for sector in industry:
        sector_groups[sector] = []
    for row in ndf.index:
        for sector in sector_groups.keys():
            if ndf.loc[row, sector] == 1:
                sector_groups[sector].append(row)
    for sector in sector_groups:
        sector_groups[sector] = pd.DataFrame(ndf.loc[sector_groups[sector],pres_features]).reset_index(drop=True)

    return sector_groups

