import os
import sys
import pickle
import numpy as np
import pandas as pd
from src.Airbnb.logger import logging
from src.Airbnb.exception import customexception
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_validate

def clean_host_response_rate(value):
    """Strip a trailing '%' from a host_response_rate value and cast to int.

    Shared by the training-time transformation and the inference pipeline so
    both apply the exact same representation for this feature. Missing
    values (NaN/None) pass through unchanged.
    """
    if pd.isna(value):
        return value
    return int(str(value).replace('%', ''))


def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
    except Exception as e:
        raise customexception(e, sys)


def regression_metrics(y_true, y_pred):
    """Compute R2, MAE, and RMSE for a set of regression predictions.

    RMSE is computed as sqrt(MSE) rather than via scikit-learn's `squared`
    parameter (deprecated/removed across recent sklearn releases), so this
    stays compatible regardless of the installed scikit-learn version.
    """
    return {
        'r2': r2_score(y_true, y_pred),
        'mae': mean_absolute_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
    }


def cross_validate_models(X_train, y_train, models, cv):
    """K-fold cross-validate each candidate model on the TRAINING SET only.

    The test set must never be passed in here - it is reserved for a single,
    final, unbiased evaluation after a model has already been selected.
    Returns, per model name: mean/std CV R2 (the primary model-selection
    metric) plus mean CV MAE and mean CV RMSE for comparison.
    """
    try:
        scoring = {
            'r2': 'r2',
            'mae': 'neg_mean_absolute_error',
            'rmse': 'neg_root_mean_squared_error',
        }
        report = {}
        for name, model in models.items():
            scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
            report[name] = {
                'cv_r2_mean': scores['test_r2'].mean(),
                'cv_r2_std': scores['test_r2'].std(),
                'cv_mae_mean': -scores['test_mae'].mean(),
                'cv_rmse_mean': -scores['test_rmse'].mean(),
            }
        return report
    except Exception as e:
        logging.info('Exception occured during cross-validation')
        raise customexception(e, sys)


def load_object(file_path):
    try:
        with open(file_path,'rb') as file_obj:
            return pickle.load(file_obj)
    except Exception as e:
        logging.info('Exception Occured in load_object function utils')
        raise customexception(e,sys)
