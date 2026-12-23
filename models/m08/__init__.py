from sklearn.ensemble import RandomForestRegressor


def build():
    return RandomForestRegressor(
        n_estimators=64,
        max_samples=0.6,
        max_leaf_nodes=4096,
        min_samples_leaf=4,
        n_jobs=4,
    )
