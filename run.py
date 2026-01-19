import argparse
import pandas as pd
from src.config import TARGET, MIN_SECTOR_SAMPLES, N_COMPS_DEFAULT
from src.features import add_intrinsic_features, build_sector_groups
from src.train import train_models
from src.explain import shap_fingerprints
from src.comps import get_sector_comps
from src.ingest import get_data

def main(ticker, n_comps):
    ndf, sector_mapping = get_data(refresh=False) #set to True to refetch

    ndf = add_intrinsic_features(ndf, sector_mapping)
    sector_groups = build_sector_groups(ndf)

    models = {}
    tests = {}
    train = {}
    models, tests, train = train_models(sector_groups)
        
    shap_all = shap_fingerprints(sector_groups, models, train)

    comps = get_sector_comps(ticker, shap_all, n_comps)

    summary =  comps['evebitda'].describe()[['mean', '50%', 'min', 'max']]
    summary = summary.to_frame().T

    new_order = ['ticker', 'evebitda', 'distance', 'net_leverage', 'cap_intensity', 'log_rev', 'ebitdamargin', 'rev_growth', 'sector']
    comps = comps[new_order]
    comps
    comps.to_csv(f"{ticker}.csv", index=False)
    print(comps)

#if run.py executed in terminal
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ticker", required=True)
    p.add_argument("n_comps", type=int, default=N_COMPS_DEFAULT)
    args = p.parse_args()
    main(args.ticker, args.n_comps)