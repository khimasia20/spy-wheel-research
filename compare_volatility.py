"""Quarterly volatility horse race, using the original walk-forward wheel settings."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
import xgboost as xgb

from conv_volatility import predict, training_data
from conv_wheel import main as replay
from wheel_search import ROOT


MODELS = ("conv", "garch", "har", "xgb")
OUT = ROOT / "model_comparison"


def variance_path(squared, omega, alpha, beta):
    """One-step conditional variances h[0] through h[n], in percent-return units."""
    initial = squared.mean()
    following, _ = lfilter([1.], [1., -beta], omega + alpha * squared, zi=[beta * initial])
    return np.r_[initial, following]


def garch_forecast(past, gap=0, horizon=63):
    # Estimate the mean from the available history. Fit variance parameters
    # by Gaussian quasi-maximum likelihood with alpha + beta strictly below 1.
    squared = np.square(100 * (past.to_numpy(dtype=float) - past.mean()))

    def objective(params):
        variance = variance_path(squared, *params)[:-1]
        return 0.5 * np.mean(np.log(variance) + squared / variance)

    result = minimize(objective, [0.02 * squared.mean(), .08, .90], method="SLSQP",
                      bounds=[(1e-9, None), (0., .9999), (0., .9999)],
                      constraints={"type": "ineq", "fun": lambda x: .9999 - x[1] - x[2]},
                      options={"ftol": 1e-10, "maxiter": 300})
    if not result.success:
        raise RuntimeError(f"GARCH fit failed: {result.message}")
    omega, alpha, beta = result.x
    persistence = alpha + beta
    long_run = omega / (1 - persistence)
    next_day = variance_path(squared, *result.x)[-1]
    variances = long_run + (next_day - long_run) * persistence ** np.arange(gap, gap + horizon)
    return dict(garch_vol=np.sqrt(252 * variances.mean()) / 100, omega=omega, alpha=alpha, beta=beta)


def har_features(windows):
    # Daily squared close returns proxy unavailable intraday realized variance.
    # Regress log quarterly volatility on log daily, weekly and monthly RMS.
    returns = windows[:, 0, :].astype(float)
    return np.column_stack([
        .5 * np.log(np.maximum(252 * np.mean(returns[:, -n:] ** 2, axis=1), 1e-10))
        for n in (1, 5, 22)
    ])


def tree_features(windows):
    returns = windows[:, 0, :].astype(float)
    columns = [har_features(windows)]
    for n in (5, 22, 63, 126):
        block = returns[:, -n:]
        columns.extend([block.sum(axis=1), block.std(axis=1),
                        np.mean(np.minimum(block, 0) ** 2, axis=1), np.abs(block).max(axis=1)])
    return np.column_stack(columns)


def regression_forecasts(train, target, test):
    design = np.column_stack([np.ones(len(train)), har_features(train)])
    coeff = np.linalg.lstsq(design, target, rcond=None)[0]
    log_har = np.column_stack([np.ones(len(test)), har_features(test)]) @ coeff

    # Shallow, regularized trees; no tuning on the evaluation quarters.
    params = dict(objective="reg:squarederror", tree_method="hist", max_depth=2,
                  eta=.05, min_child_weight=12, reg_lambda=5., seed=11, nthread=1)
    training = xgb.DMatrix(tree_features(train), label=target, nthread=1)
    booster = xgb.train(params, training, num_boost_round=80)
    log_tree = booster.inplace_predict(tree_features(test))
    return np.exp(log_har), np.exp(log_tree.astype(float))


def challengers(returns, quarter, *, provisional=False):
    past = returns.loc[returns.index < quarter.start_time]
    train, target, test, _ = training_data(past, quarter, provisional=provisional)
    har, tree = regression_forecasts(train, target, test)
    # For a mid-month preview, allow variance to evolve until the quarter starts.
    gap = len(pd.bdate_range(past.index[-1], quarter.start_time, inclusive="neither")) if provisional else 0
    return dict(har_vol=har[0], xgb_vol=tree[0], **garch_forecast(past, gap))


def predict_all(returns, quarter, *, provisional=False):
    other = challengers(returns, quarter, provisional=provisional)
    return {**predict(returns, quarter, provisional=provisional), **other}


if __name__ == "__main__":
    replay(predict_all, MODELS, OUT)
