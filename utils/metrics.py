# utils/metrics.py

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score


def _nrmse(y_true, rmse):
    """RMSE normalized by the range of the true values. Not one of the paper's stated metrics — a convenience extra."""
    value_range = np.max(y_true) - np.min(y_true)
    return rmse / value_range if value_range > 0 else np.nan


def _rae(y_true, y_pred):
    """Relative Absolute Error (paper eq. 19): MAE vs. the error of always predicting the mean."""
    mae = mean_absolute_error(y_true, y_pred)
    baseline_mae = np.mean(np.abs(y_true - np.mean(y_true)))
    return mae / baseline_mae if baseline_mae > 0 else np.nan


def _corr(y_true, y_pred):
    """
    Empirical (Pearson) correlation coefficient. Not one of the paper's
    reported metrics (Section 3.4: MAE, MAPE, RMSE, R^2; eq. 19: RAE) —
    included only as an extra diagnostic.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    y_true_c, y_pred_c = y_true - y_true.mean(), y_pred - y_pred.mean()
    denom = np.sqrt(np.sum(y_true_c ** 2) * np.sum(y_pred_c ** 2))
    return np.sum(y_true_c * y_pred_c) / denom if denom > 0 else np.nan


def results_evaluation(y_true, y_pred):
    """
    Returns (mse, rmse, nrmse, mae, mape, rae, r2, corr).

    mae, mape, rmse, r2 are the paper's four reported metrics (eq. 15-18);
    rae is its fifth (eq. 19). mse/nrmse/corr are extras, not in the paper.

    mape is computed on every point with NO outlier trimming — the paper's
    own Table 7 reports high renewable-generation MAPE (26-48%) precisely
    because MAPE blows up near zero-valued points; filtering those out
    would understate error and stop matching the paper's numbers.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    nrmse = _nrmse(y_true, rmse)
    mae = mean_absolute_error(y_true, y_pred)
    # sklearn returns a fraction; paper reports %
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    rae = _rae(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    corr = _corr(y_true, y_pred)

    return mse, rmse, nrmse, mae, mape, rae, r2, corr
