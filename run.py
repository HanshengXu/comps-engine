import argparse

from src.config import N_COMPS_DEFAULT
from src.ingest import get_data
from src.features import add_intrinsic_features, build_sector_groups
from src.train import train_models
from src.explain import shap_fingerprints
from src.comps import get_sector_comps


def main(ticker, n_comps):
    print("Loading data...")
    ndf, sector_mapping = get_data(refresh=False)  # set refresh=True to refetch

    print("Engineering features...")
    ndf = add_intrinsic_features(ndf, sector_mapping)
    sector_groups = build_sector_groups(ndf)

    print("Training per-sector models...")
    models, scores = train_models(sector_groups)

    print("Computing SHAP fingerprints...")
    shap_all = shap_fingerprints(sector_groups, models)

    print(f"Finding {n_comps} comps for {ticker}...")
    comps, target = get_sector_comps(ticker, shap_all, n_comps)

    cols = ['ticker', 'evebitda', 'distance', 'net_leverage', 'cap_intensity',
            'log_rev', 'ebitdamargin', 'rev_growth', 'sector']
    comps = comps[cols]
    comps.to_csv(f"{ticker}_comps.csv", index=False)

    print(f"\nComps for {ticker} ({target['sector']}), actual EV/EBITDA {target['evebitda']:.1f}x")
    print(comps.to_string(index=False))
    s = comps['evebitda']
    print(f"\nImplied EV/EBITDA: median {s.median():.1f}x, range {s.min():.1f}x to {s.max():.1f}x")
    print(f"Held-out R^2 of the {target['sector']} model: {scores[target['sector']]:.2f}")
    print(f"\nSaved to {ticker}_comps.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="ML-based comparable company analysis")
    p.add_argument("ticker", help="Ticker symbol (e.g., CAT)")
    p.add_argument("-n", "--n_comps", type=int, default=N_COMPS_DEFAULT,
                   help=f"Number of comps to return (default: {N_COMPS_DEFAULT})")
    args = p.parse_args()
    main(args.ticker.upper(), args.n_comps)
