import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from src.Airbnb.logger import logging
from catboost import CatBoostRegressor
from src.Airbnb.utils.utils import save_object, cross_validate_models, regression_metrics
from src.Airbnb.exception import customexception
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import KFold

# Fixed seed used everywhere randomness is possible (CV fold assignment and
# stochastic estimators), so a training run is reproducible end to end.
RANDOM_STATE = 42


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join('Artifacts', 'Model.pkl')


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initate_model_training(self, train_array, test_array):
        try:
            logging.info('Splitting Dependent and Independent variables from train and test data')
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            models = {
                'LinearRegression': LinearRegression(),
                'Lasso': Lasso(random_state=RANDOM_STATE),
                'Ridge': Ridge(random_state=RANDOM_STATE),
                'Elasticnet': ElasticNet(random_state=RANDOM_STATE),
                'RandomForestRegressor': RandomForestRegressor(random_state=RANDOM_STATE),
                'GradientBoostingRegressor': GradientBoostingRegressor(random_state=RANDOM_STATE),
                'CatBoostRegressor': CatBoostRegressor(random_state=RANDOM_STATE, verbose=False)
            }

            # ---- Model selection: 5-fold CV on the TRAINING SET ONLY ----
            # X_test / y_test are not passed in here. Selecting a model based
            # on test-set performance would let the test set leak into model
            # selection, biasing the final "unbiased" evaluation below.
            cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            cv_report = cross_validate_models(X_train, y_train, models, cv)

            print('\nModel Comparison - 5-Fold Cross-Validation (training data only, log_price scale)')
            print(f"{'Model':<28}{'CV R2 (mean)':>14}{'CV R2 (std)':>14}{'CV MAE':>12}{'CV RMSE':>12}")
            for name, m in cv_report.items():
                print(f"{name:<28}{m['cv_r2_mean']:>14.4f}{m['cv_r2_std']:>14.4f}{m['cv_mae_mean']:>12.4f}{m['cv_rmse_mean']:>12.4f}")
            print('\n====================================================================================\n')
            logging.info(f'Cross-Validation Report (train set only): {cv_report}')

            # ---- Select best model by mean CV R2 (primary metric) ----
            best_model_name = max(cv_report, key=lambda name: cv_report[name]['cv_r2_mean'])
            best_model = models[best_model_name]

            print(f'Best Model Selected by CV R2: {best_model_name} '
                  f"(mean CV R2 = {cv_report[best_model_name]['cv_r2_mean']:.4f}, "
                  f"std = {cv_report[best_model_name]['cv_r2_std']:.4f})")
            logging.info(f'Best Model Selected by CV R2: {best_model_name}')

            # ---- Refit the selected model on the FULL training set ----
            best_model.fit(X_train, y_train)

            # ---- Overfitting check: train vs CV vs test, same metrics ----
            train_metrics = regression_metrics(y_train, best_model.predict(X_train))

            # ---- Final, ONE-TIME evaluation on the untouched test set ----
            # This is the only place the test set is used, and only after the
            # model has already been chosen via cross-validation above.
            test_metrics = regression_metrics(y_test, best_model.predict(X_test))

            print(f'Train vs CV vs Test performance for the selected model ({best_model_name}), log_price scale:')
            print(f"  Train -> R2: {train_metrics['r2']:.4f}  MAE: {train_metrics['mae']:.4f}  RMSE: {train_metrics['rmse']:.4f}")
            print(f"  CV    -> R2: {cv_report[best_model_name]['cv_r2_mean']:.4f}  "
                  f"MAE: {cv_report[best_model_name]['cv_mae_mean']:.4f}  "
                  f"RMSE: {cv_report[best_model_name]['cv_rmse_mean']:.4f}")
            print(f"  Test  -> R2: {test_metrics['r2']:.4f}  MAE: {test_metrics['mae']:.4f}  RMSE: {test_metrics['rmse']:.4f}")
            print('\n====================================================================================\n')

            logging.info(f'Train metrics (selected model): {train_metrics}')
            logging.info(f'CV metrics (selected model): {cv_report[best_model_name]}')
            logging.info(f'Test metrics (selected model, final unbiased evaluation): {test_metrics}')

            save_object(file_path=self.model_trainer_config.trained_model_file_path, obj=best_model)
            logging.info(f'Saved final model ({best_model_name}) to {self.model_trainer_config.trained_model_file_path}')

            return {
                'cv_report': cv_report,
                'best_model_name': best_model_name,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
            }

        except Exception as e:
            logging.info('Exception occured at Model Training')
            raise customexception(e, sys)