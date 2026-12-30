import numpy as np
import pandas as pd


def add_intrinsic_features(ndf, sector_mapping):
    """Compute the intrinsic (non-valuation) features used by the model."""
    col = ['ticker', 'dimension', 'datekey',
           'marketcap', 'assets', 'revenueusd', 'ebitdamargin',
           'debt', 'ebitda', 'cashnequsd', 'evebitda']
    ndf = ndf[col].copy()
    ndf['datekey'] = pd.to_datetime(ndf['datekey'])
    ndf = ndf.sort_values(['ticker', 'datekey'])

    # Keep firms with positive revenue, EBITDA and multiple so ratios and logs are meaningful
    ndf = ndf[(ndf['revenueusd'] > 0) & (ndf['ebitda'] > 0) & (ndf['evebitda'] > 0)]

    ndf['net_leverage'] = (ndf['debt'] - ndf['cashnequsd']) / ndf['ebitda']
    ndf['cap_intensity'] = ndf['assets'] / ndf['revenueusd']
    ndf['log_rev'] = np.log(ndf['revenueusd'])
    # One-year revenue growth within each firm; a firm's first year has no prior year
    ndf['rev_growth'] = ndf.groupby('ticker')['revenueusd'].pct_change()

    # GICS sector from the S&P 500 constituent list; firms without one are dropped
    ndf['sector'] = ndf['ticker'].map(sector_mapping)

    needed = ['net_leverage', 'cap_intensity', 'log_rev', 'ebitdamargin', 'rev_growth', 'sector']
    ndf = ndf.replace([np.inf, -np.inf], np.nan).dropna(subset=needed)
    return ndf


def build_sector_groups(ndf):
    """Map each sector to a DataFrame of its firm-years."""
    keep = ['ticker', 'datekey', 'sector', 'net_leverage', 'cap_intensity',
            'log_rev', 'ebitdamargin', 'rev_growth', 'evebitda']
    return {sector: grp[keep].reset_index(drop=True)
            for sector, grp in ndf.groupby('sector')}
