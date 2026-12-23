from sklearn.ensemble import HistGradientBoostingRegressor


def build():
    return HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.07, max_leaf_nodes=31, early_stopping=False
    )
