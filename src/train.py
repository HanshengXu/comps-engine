from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit

from .config import FEATURES, TARGET, MIN_SECTOR_SAMPLES, TEST_SIZE, RANDOM_STATE


def build_model(df_sector):
    """Train one sector's model. The split is by ticker, so no firm appears
    in both the training and the test set."""
    X = df_sector[FEATURES]
    y = df_sector[TARGET]

    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups=df_sector['ticker']))

    model = GradientBoostingRegressor(random_state=RANDOM_STATE)
    model.fit(X.iloc[train_idx], y.iloc[train_idx])

    test_r2 = r2_score(y.iloc[test_idx], model.predict(X.iloc[test_idx]))
    return model, test_r2


def train_models(sector_groups):
    """Train a sector-specific model of how fundamentals map to EV/EBITDA."""
    models, scores = {}, {}
    for sector, df_sector in sector_groups.items():
        if len(df_sector) >= MIN_SECTOR_SAMPLES and df_sector['ticker'].nunique() >= 5:
            models[sector], scores[sector] = build_model(df_sector)
    return models, scores
