"""Ordinary Random Forest with mean-valued leaves (no Ridge leaves)."""
from sklearn.ensemble import RandomForestRegressor

PARAMETERS = dict(n_estimators=150, max_depth=15, min_samples_leaf=2,
                  random_state=42, n_jobs=2, bootstrap=True, max_features=1.0)


def make_model():
    return RandomForestRegressor(**PARAMETERS)
