"""Ordinary least squares: price = intercept + sum(coefficient * input)."""
from sklearn.linear_model import LinearRegression


def make_model():
    # scikit-learn solves least squares; I do not implement a new solver here.
    return LinearRegression()
