# Airbnb Price Prediction ML

An end-to-end Machine Learning web application designed to forecast optimal Airbnb listing prices. The project incorporates robust data preprocessing, automated feature engineering, regression modeling, and a responsive Flask interface to deliver accurate real-time price estimations.

---

## 📌 Project Overview
Pricing rental properties accurately is critical for maximizing occupancy and revenue. This project models historical listing attributes—such as location, property type, room configurations, and amenities—to predict fair market prices per night using supervised learning algorithms.

---

## 🚀 Key Features
* **Data Processing & Feature Engineering**: Automated handling of missing values, categorical encoding (One-Hot / Target Encoding), and feature scaling.
* **Model Training & Evaluation**: Benchmarked multiple regression algorithms (Linear Regression, Random Forest, Gradient Boosting) using metrics like $R^2$, RMSE, and MAE.
* **Modular Pipeline Architecture**: Production-ready, decoupled training and inference pipelines (`src/Airbnb/pipelines`).
* **Web UI Deployment**: Interactive Flask web interface for real-time user input and instant prediction output.

---

## 🛠️ Tech Stack
* **Language**: Python 3.8+
* **Machine Learning**: Scikit-Learn, NumPy, Pandas
* **Web Framework**: Flask, Jinja2, HTML5, CSS3
* **Development & Version Control**: Git, GitHub Actions

---

## 📂 Project Structure
```text
├── src/
│   └── Airbnb/
│       ├── components/          # Data ingestion, transformation & model trainer
│       ├── pipelines/           # Training and prediction execution pipelines
│       └── utils/               # Common helper utilities and logging
├── templates/                   # HTML UI pages (index.html, error.html)
├── static/                      # CSS styling and assets
├── artifacts/                   # Serialized model pickles and preprocessor objects
├── app.py                       # Flask application entry point
├── requirements.txt             # Project dependencies
└── README.md

-----

## Quickstart

1. **Clone the repository**
   ```bash
   git clone [https://github.com/laxmanr-wq/airbnb-price-prediction-ml.git](https://github.com/laxmanr-wq/airbnb-price-prediction-ml.git)
   cd airbnb-price-prediction-ml
