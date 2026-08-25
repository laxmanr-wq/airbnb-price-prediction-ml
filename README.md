# Airbnb Price Prediction

An end-to-end machine learning system that predicts nightly Airbnb listing prices from property, host, and location attributes. The project covers the full pipeline — data ingestion, leakage-safe preprocessing, cross-validated model selection, a Flask prediction API, and a Dockerized, Gunicorn-served deployment.

## Project Overview

Given attributes of an Airbnb listing (property type, room type, location, amenities, host metadata, review history, etc.), the system predicts what the listing should cost per night. A trained `ColumnTransformer` preprocesses raw inputs, a `CatBoostRegressor` (selected via cross-validation, see below) produces a prediction, and a Flask web app exposes this as a simple form-based interface.

## Problem Statement

This is a supervised regression problem. The dataset's target column is `log_price` — the natural logarithm of the nightly price — rather than the raw price itself. The model is trained and evaluated directly on `log_price`. At inference time, the prediction pipeline applies the inverse transform (`exp`) before showing a result to the user, so the Flask app always displays an actual dollar amount, not a log value. Internally, all cross-validation and test metrics reported below are computed on the log-price scale the model was actually trained on.

## Dataset

The dataset consists of historical Airbnb listings across six U.S. cities (New York City, San Francisco, Washington D.C., Los Angeles, Chicago, and Boston), with columns covering:

- **Target**: `log_price`
- **Property attributes**: `property_type`, `room_type`, `bed_type`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `amenities`
- **Host attributes**: `host_response_rate`, `host_has_profile_pic`, `host_identity_verified`, `instant_bookable`
- **Location**: `city`, `latitude`, `longitude`
- **Booking policy**: `cancellation_policy`, `cleaning_fee`
- **Review history**: `number_of_reviews`, `review_scores_rating`

The pipeline's own ingestion/split run produced **59,288 training rows** and **14,823 test rows** from the source CSV.

**The canonical dataset CSV is intentionally not committed to this repository** (it is listed in `.gitignore`) because it exceeds a size appropriate for a Git repository. To run the pipeline locally:

1. Place the source CSV at `Notebook_Experiments/Data/Airbnb_Data.csv` with the columns described above.
2. Run the training pipeline (see [Local Setup](#local-setup)) — it will read this file, write `Artifacts/raw_data.csv`, and generate the train/test split.

If you don't have the original CSV, the repository still works out of the box for **inference only**, since a trained `Model.pkl` and `Preprocessor.pkl` are already included (see [Model Artifacts](#model-artifacts)).

## Machine Learning Workflow

```
Dataset (local CSV)
    ↓
Data Ingestion (train/test split, 80/20)
    ↓
Data Cleaning (host_response_rate parsing, amenities count)
    ↓
Feature Preprocessing (ColumnTransformer: impute + scale + encode)
    ↓
5-Fold Cross-Validation on the TRAINING SET ONLY
    ↓
Model Comparison (7 candidate regressors)
    ↓
Best-Model Selection (highest mean CV R²)
    ↓
Refit Selected Model on Full Training Data
    ↓
Final, One-Time Evaluation on the Untouched Test Set
    ↓
Model Serialization (Model.pkl, Preprocessor.pkl)
    ↓
Prediction Pipeline (inverse log-transform to actual price)
    ↓
Flask Application
    ↓
Gunicorn (production WSGI server)
    ↓
Docker Container
```

The test set is held out entirely during model selection — cross-validation runs only on the training split, and the test set is used exactly once, after the winning model has already been chosen, to report an unbiased final score.

## Data Preprocessing

Implemented in `src/Airbnb/components/Data_transformation.py`:

- **`host_response_rate` cleaning**: string values like `"95%"` are stripped of the `%` and cast to numeric (shared helper used identically in both training and inference, so the representation never drifts between the two).
- **`amenities` feature**: the raw amenities list is converted to a count of listed amenities.
- **Numerical features** (`amenities`, `accommodates`, `bathrooms`, `latitude`, `longitude`, `host_response_rate`, `number_of_reviews`, `review_scores_rating`, `bedrooms`, `beds`): missing values imputed with the median, then standardized (`StandardScaler`).
- **Categorical features** (`property_type`, `room_type`, `bed_type`, `cancellation_policy`, `cleaning_fee`, `city`, `host_has_profile_pic`, `host_identity_verified`, `instant_bookable`): missing values imputed with the most frequent category, then ordinal-encoded against a fixed, known category list (unrecognized categories at inference time fall back to a defined "unknown" code rather than raising an error), then scaled.
- Both pipelines are combined into a single `sklearn.compose.ColumnTransformer`, **fit only on the training split** and applied unchanged (`transform`, not `fit_transform`) to the test split and to inference-time requests — the same object (`Artifacts/Preprocessor.pkl`) is used in both training and the Flask app.

No additional feature engineering (e.g., derived date features, geospatial clustering) is currently implemented — see [Limitations](#limitations).

## Models Evaluated

Seven regression models were compared using 5-fold cross-validation (`KFold(n_splits=5, shuffle=True, random_state=42)`) on the training set only. Reported R² is the primary model-selection metric; MAE and RMSE are shown for comparison. All values are on the **log-price scale**.

| Model | CV R² (mean) | CV R² (std) | CV MAE | CV RMSE |
|---|---|---|---|---|
| LinearRegression | 0.5339 | 0.0050 | 0.3675 | 0.4898 |
| Lasso | -0.0001 | 0.0001 | 0.5617 | 0.7175 |
| Ridge | 0.5339 | 0.0050 | 0.3675 | 0.4898 |
| ElasticNet | -0.0001 | 0.0001 | 0.5617 | 0.7175 |
| RandomForestRegressor | 0.6906 | 0.0076 | 0.2862 | 0.3991 |
| GradientBoostingRegressor | 0.6656 | 0.0060 | 0.3038 | 0.4148 |
| **CatBoostRegressor** | **0.7107** | 0.0072 | 0.2790 | 0.3859 |

**CatBoostRegressor was selected** as the final model — it achieved the highest mean cross-validated R² among the seven candidates.

## Final Model Performance

After selection, `CatBoostRegressor` was refit on the full training set and evaluated once on the previously untouched test set. All figures are on the **log-price scale** (the scale the model is trained on) — not dollar-scale MAE/RMSE.

| Metric | Train | CV | Test |
|---|---|---|---|
| R² | 0.7490 | 0.7107 | 0.7124 |
| MAE | 0.2618 | 0.2790 | 0.2777 |
| RMSE | 0.3595 | 0.3859 | 0.3844 |

The test R² (0.7124) is close to the cross-validated R² (0.7107), which suggests the model generalizes consistently for this particular train/test split. This is a useful consistency signal, not a formal guarantee against overfitting — it reflects performance on one split of one dataset, not a claim that the model can't overfit under different conditions.

For user-facing predictions, the Flask application applies `exp()` to the model's raw log-price output to display an actual dollar amount — the metrics above describe model fit on the log scale the model actually optimizes, not on dollar-denominated errors.

## Why CatBoost?

`CatBoostRegressor` was chosen strictly because it produced the highest mean 5-fold cross-validated R² (0.7107) among the seven models compared on this dataset and this feature set. This is not a claim that gradient-boosted trees or CatBoost specifically are the best choice for Airbnb pricing in general — only that it performed best under this project's evaluation methodology.

## Project Architecture

```mermaid
flowchart TD
    A[Airbnb Dataset] --> B[Data Ingestion]
    B --> C[Train/Test Split]
    C --> D[Preprocessing - ColumnTransformer]
    D --> E[5-Fold Cross-Validation]
    E --> F[Model Comparison - 7 candidates]
    F --> G[CatBoostRegressor Selected]
    G --> H[Refit on Full Training Data]
    H --> I[Model.pkl]
    D --> J[Preprocessor.pkl]
    I --> K[Prediction Pipeline]
    J --> K
    K --> L[Flask Application]
    L --> M[Gunicorn]
    M --> N[Docker Container]
```

## Project Structure

```
.
├── app.py                                  # Flask application entry point
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── setup.py
├── Artifacts/
│   ├── Model.pkl                           # Trained CatBoostRegressor (tracked)
│   └── Preprocessor.pkl                    # Fitted ColumnTransformer (tracked)
├── Notebook_Experiments/
│   ├── Airbnb_Price_Prediction.ipynb       # Modeling experiments
│   ├── Exploratory_Data_Analysis.ipynb     # EDA
│   └── Data/                               # Local dataset location (gitignored)
├── src/Airbnb/
│   ├── components/
│   │   ├── Data_ingestion.py               # Reads CSV, produces train/test split
│   │   ├── Data_transformation.py          # Preprocessing (ColumnTransformer)
│   │   └── Model_trainer.py                # Cross-validation + model selection
│   ├── pipelines/
│   │   ├── Training_pipeline.py            # Orchestrates ingestion → training
│   │   └── Prediction_Pipeline.py          # Inference-time data handling
│   ├── utils/
│   │   └── utils.py                        # Metrics, CV helpers, save/load
│   ├── logger.py
│   └── exception.py
├── templates/
│   ├── index.html                          # Prediction form + result display
│   └── error.html
└── static/
    └── style.css
```

## Local Setup

### A. Running the already-trained prediction application (no retraining required)

`Artifacts/Model.pkl` and `Artifacts/Preprocessor.pkl` are already included in this repository, so the Flask app works immediately without running the training pipeline.

```bash
git clone https://github.com/naresh-naik/airbnb-price-prediction-ml.git
cd airbnb-price-prediction-ml

python -m venv airbnbenv
source airbnbenv/bin/activate      # Windows: airbnbenv\Scripts\activate

pip install -r requirements.txt

python app.py
```

Open `http://localhost:8080` in a browser, fill in the form, and submit to get a predicted price.

### B. Retraining the model from the dataset

Only needed if you want to regenerate `Model.pkl`/`Preprocessor.pkl` yourself (e.g., with a different dataset snapshot).

1. Place the source CSV at `Notebook_Experiments/Data/Airbnb_Data.csv` (see [Dataset](#dataset)).
2. Run the training pipeline:
   ```bash
   python -m src.Airbnb.pipelines.Training_pipeline
   ```
   This regenerates `Artifacts/raw_data.csv`, `train_data.csv`, `test_data.csv`, runs 5-fold cross-validation across the seven candidate models, and overwrites `Artifacts/Model.pkl` and `Artifacts/Preprocessor.pkl` with the newly selected model.
3. Run `python app.py` as in option A to serve predictions from the newly trained artifacts.

## Notebook Environment

`Notebook_Experiments/Exploratory_Data_Analysis.ipynb` and `Airbnb_Price_Prediction.ipynb` use `matplotlib`, `seaborn`, and (in the modeling notebook) `evidently` for visualization and drift reporting. These are **not** included in `requirements.txt`, which is deliberately scoped to what the production pipeline and Flask app actually need (`numpy`, `pandas`, `scikit-learn`, `flask`, `gunicorn`, `catboost`) — keeping the deployable image lean. To run the notebooks, install the additional packages they import (e.g., `pip install matplotlib seaborn evidently`) in your own environment. A dedicated `requirements-dev.txt` could formalize this split if notebook reproducibility becomes a priority.

## Docker

The application is containerized with a production WSGI server (Gunicorn) rather than Flask's development server.

```bash
docker build -t airbnb-price-prediction .
docker run --rm -p 8080:8080 airbnb-price-prediction
```

The app is then available at `http://localhost:8080`, identical to the local Flask setup. Key points about the image:

- Base image: `python:3.11-slim`.
- Served by `gunicorn`, bound to `0.0.0.0:${PORT}` (defaults to `8080`, overridable via `docker run -e PORT=...`).
- `.dockerignore` excludes the large training CSVs, notebooks, logs, and CatBoost's training-log directory from the build context — only `Model.pkl` and `Preprocessor.pkl` are copied into the image, not the raw/train/test CSVs.
- No cloud hosting is currently set up; this documents local Docker usage only.

## Inference Example

A form submission with the following representative values —

```
property_type=Apartment, room_type=Entire home/apt, city=NYC,
accommodates=3, bathrooms=1, bedrooms=1, beds=1, amenities=10,
cancellation_policy=strict, cleaning_fee=True, host_response_rate=95,
latitude=40.7128, longitude=-74.0060, number_of_reviews=25, review_scores_rating=95
```

— produced a predicted price of **$172.98** during validation (confirmed identical across the standalone prediction pipeline, the local Flask app, and the Dockerized/Gunicorn deployment). This is a single example prediction for one specific listing profile, not a general benchmark or expected price for all Airbnb listings.

## Model Artifacts

`Artifacts/Model.pkl` (~1.1MB) and `Artifacts/Preprocessor.pkl` (~5KB) are committed to this repository, unlike the training datasets. They're small enough to track directly, and including them means the application is immediately usable after cloning without requiring a training run first.

**Compatibility note**: `Preprocessor.pkl` was pickled with `scikit-learn==1.7.2`. `requirements.txt` pins this exact version because scikit-learn's pickle format is not guaranteed compatible across releases — unpickling this artifact under a different scikit-learn version has been observed to fail. If the model is ever retrained with a different scikit-learn version, this pin must be updated to match, or the artifacts will need to be regenerated.

## Limitations

- Test R² of ~0.71 leaves meaningful unexplained variance — roughly 29% of the variation in log-price is not captured by the current model and features.
- `Lasso` and `ElasticNet` performed close to a naive mean-predictor (R² ≈ 0) at their default `alpha=1.0` — the default regularization strength is too strong for this feature set; neither has been tuned.
- No hyperparameter tuning has been performed on any model — all seven were compared with default (or near-default) hyperparameters.
- Feature engineering is currently minimal (amenities count, host response rate cleaning); no derived date-based, geospatial, or text-based features are implemented.
- The dataset is a historical snapshot; real-world Airbnb pricing dynamics change over time and by market, which this model does not account for.
- Reported CV/train/test metrics are on the log-price scale the model was trained on, not directly interpretable as dollar error without applying the inverse transform.
- There is currently no cloud deployment or automated retraining — the project runs locally or in a local Docker container. A basic CI workflow (`.github/workflows/ci.yml`) runs syntax checks, import checks, and a prediction smoke test on push/PR, but does not build/publish the Docker image or deploy anywhere.

## Future Improvements

The following are realistic next steps, not yet implemented:

- Hyperparameter tuning (e.g., `GridSearchCV`/`RandomizedSearchCV`) for the selected model and stronger regularization tuning for `Lasso`/`ElasticNet`.
- Additional feature engineering (host tenure from `host_since`, review recency, geospatial features).
- Additional validation strategies beyond a single 80/20 split (e.g., repeated CV, nested CV).
- Model explainability / feature importance reporting.
- A dedicated `requirements-dev.txt` to formally separate notebook dependencies from the production pipeline.
- Extending CI to build/test the Docker image, not just the Python package.
- Cloud deployment of the Docker image.

## Author

Naresh Naik

GitHub: https://github.com/naresh-naik
LinkedIn: https://www.linkedin.com/in/naresh-naik-487297259/
