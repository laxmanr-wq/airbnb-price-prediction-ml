<div align="center">

#  Airbnb Listing Price Prediction Engine
### *An Industrial-Grade, Modular End-to-End Machine Learning System for Rental Valuation*

[![Python Version](https://img.shields.io/badge/Python-3.8%20%7C%203.9%20%7C%203.10%20%7C%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Code Style: Black](https://img.shields.io/badge/Code%20Style-Black-000000.svg?style=for-the-badge)](https://github.com/psf/black)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

<p align="center">
  <b>Dynamic Pricing • Multi-Model Regression • Scikit-Learn Pipelines • Production-Ready Inference Engine</b>
</p>

---

</div>

##  Table of Contents
1. [Executive Summary & Problem Statement](#-executive-summary--problem-statement)
2. [End-to-End Solution Architecture](#-end-to-end-solution-architecture)
3. [Key Architectural Highlights](#-key-architectural-highlights)
4. [Technology Stack & Frameworks](#-technology-stack--frameworks)
5. [Data Pipeline & Feature Engineering](#-data-pipeline--feature-engineering)
6. [Modeling Strategy & Benchmarking](#-modeling-strategy--benchmarking)
7. [Directory & Package Structure](#-directory--package-structure)
8. [Setup, Installation & Execution](#-setup-installation--execution)
9. [Inference Pipeline & Flask Web Interface](#-inference-pipeline--flask-web-interface)
10. [Enterprise Reliability: Logging & Exception Handling](#-enterprise-reliability-logging--exception-handling)
11. [Production Deployment & Containerization](#-production-deployment--containerization)
12. [Future Development Roadmap](#-future-development-roadmap)
13. [Contributing Guidelines](#-contributing-guidelines)
14. [License & Acknowledgments](#-license--acknowledgments)

---

##  Executive Summary & Problem Statement

Setting the nightly price for short-term rental properties on platforms like Airbnb is an asymmetric decision problem:
* **Overpricing**: Induces high friction in conversion funnels, leading to low occupancy rates, poor search algorithm ranking, and lost gross booking revenue.
* **Underpricing**: Drives high booking volumes but sacrifices unit margins and yields sub-optimal revenue per available room (RevPAR).

This repository implements an end-to-end Machine Learning pipeline designed to compute the **optimal listing price per night ($)**. The system models complex interactions across multidimensional property features—including physical room configurations, historical availability patterns, host reliability markers, and geographic location points—to deliver instant, data-driven valuations.

---

##  End-to-End Solution Architecture

The application adheres to clean architecture principles, decoupling data transformation from model training and isolating the prediction runtime from the presentation layer:

```text
                                  DATA INGESTION & TRAINING PHASE
  +----------------------+
  | Raw Airbnb Data (.csv)|
  +----------+-----------+
             |
             v
  +----------------------+      Train/Test Split (80/20)      +-------------------------+
  |  Data Ingestion      | =================================> | train.csv & test.csv    |
  | (data_ingestion.py)  |                                    +------------+------------+
  +----------------------+                                                 |
                                                                           v
  +----------------------+      Transformations & Imputations +-------------------------+
  | Data Transformation  | <================================= | Preprocessing Pipeline  |
  | (data_transform.py)  |                                    +------------+------------+
  +----------+-----------+                                                 |
             |                                                             v
             | Save Preprocessor Artifact                    +-------------------------+
             +---------------------------------------------> |   preprocessor.pkl      |
             |                                               +-------------------------+
             v
  +----------------------+      Hyperparameter Tuning (CV)   +-------------------------+
  |    Model Trainer     | =================================> | Multi-Model Evaluation  |
  |  (model_trainer.py)  |                                    +------------+------------+
  +----------+-----------+                                                 |
             |                                                             v
             | Save Winning Model Artifact                   +-------------------------+
             +---------------------------------------------> |       model.pkl         |
                                                             +-------------------------+

                                   ONLINE INFERENCE & SERVING PHASE
  +----------------------+
  | User Web Form (UI)   |
  +----------+-----------+
             | Form Submission (HTTP POST)
             v
  +----------------------+      Load Artifacts               +-------------------------+
  |  Flask Web App       | <-------------------------------- | preprocessor.pkl        |
  |  (app.py / Predict)  | <-------------------------------- | model.pkl               |
  +----------+-----------+                                   +-------------------------+
             |
             | Normalized Matrix Ingestion -> Prediction Calculation
             v
  +----------------------+
  | Render Predicted Val | ===> Display Estimated Fair Market Price ($/Night)
  +----------------------+

├── Structural Specifications
│   ├── accommodates         : Total guest capacity (Integer)
│   ├── bedrooms             : Total count of dedicated bedrooms (Float/Integer)
│   ├── beds                 : Available sleeping beds (Integer)
│   └── bathrooms            : Count of bathroom suites (Float)
├── Listing Categorization
│   ├── room_type            : Entire home/apt, Private room, Shared room, Hotel room
│   └── property_type        : Apartment, Condominium, Loft, House, Villa, etc.
├── Geographic Coordinates
│   ├── latitude             : Exact coordinate latitude (Float64)
│   ├── longitude            : Exact coordinate longitude (Float64)
│   └── neighbourhood_group  : Urban macro-zones/boroughs (Categorical)
└── Operational & Booking Metrics
    ├── minimum_nights       : Minimum allowed duration per stay (Integer)
    ├── number_of_reviews    : Lifetime social proof score count (Integer)
    ├── reviews_per_month    : Frequency indicator of listing velocity (Float)
    └── availability_365     : Projected days open for booking per year (0 - 365)


from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Numerical Pipeline: Impute missing entries with median and scale
numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
    ]
)

# Categorical Pipeline: Impute with mode and encode
categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "one_hot_encoder",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ),
        ("scaler", StandardScaler(with_mean=False)),
    ]
)

# Combined Preprocessing Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num_pipeline", numerical_pipeline, numerical_features),
        ("cat_pipeline", categorical_pipeline, categorical_features),
    ]
)
