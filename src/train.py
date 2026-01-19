import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor

from .config import RANDOM_STATE
from.config import BASE_FEATURES

#Train a industry-specific ML model to learn relationship between feature metrics to EV/EBITDA
#EV/EBITDA used as a learning signal
def build_model(df_sector, features):
    X = df_sector[features].drop(columns=['evebitda'])
    y = df_sector['evebitda']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size = 0.2, random_state = RANDOM_STATE)

    pipe = Pipeline([
        ("gb", GradientBoostingRegressor(random_state=42))
    ])
    pipe.fit(X_train, y_train)
    
    return pipe, [X_test, y_test], X_train

def train_models(sector_groups):
    models = {}
    tests = {}
    train = {}

    #Collecting all industry-specific models, training sets, and test sets
    for sector in sector_groups.keys():
        if len(sector_groups[sector]) > 5:
            models[sector], tests[sector] , train[sector] = build_model(sector_groups[sector], BASE_FEATURES)

    return models, tests, train