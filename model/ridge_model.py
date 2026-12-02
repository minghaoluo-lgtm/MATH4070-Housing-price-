"""Ridge: minimize squared training errors + alpha * squared coefficient norm."""
from sklearn.linear_model import Ridge

ALPHA = 100.0


def make_model():
    # Keep the project's previously selected penalty; do not retune on these folds.
    # The intercept is fitted separately and is not penalized.
    return Ridge(alpha=ALPHA)
