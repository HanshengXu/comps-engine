import pandas as pd
import shap

from .config import FEATURES


def shap_fingerprints(sector_groups, models):
    """SHAP values give each firm-year a valuation-driver fingerprint: how much
    each feature pushes its predicted EV/EBITDA above or below the sector average."""
    frames = []
    for sector, df_sector in sector_groups.items():
        if sector not in models:
            continue
        explainer = shap.TreeExplainer(models[sector])
        values = explainer(df_sector[FEATURES]).values

        shap_df = pd.DataFrame(values, columns=[f"shap_{f}" for f in FEATURES], index=df_sector.index)
        shap_df = pd.concat([df_sector[['ticker', 'datekey', 'sector', 'evebitda'] + FEATURES], shap_df], axis=1)
        frames.append(shap_df)

    shap_all = pd.concat(frames, ignore_index=True)
    # One fingerprint per firm: its most recent fiscal year
    return (shap_all.sort_values('datekey')
                    .groupby('ticker', as_index=False).tail(1)
                    .reset_index(drop=True))
