# Bike Sharing Demand Prediction Using Machine Learning

**Name:** Ayush Bhatta | **Roll No:** 31 | **SIC:** 24BCSG55

A simple, reproducible machine-learning pipeline that predicts the **number of bike rentals in a given hour** from time and weather information, using the UCI Bike Sharing Dataset (Capital Bikeshare, Washington D.C., 2011-2012).

## Problem

Bike-sharing demand changes with the hour of day, weather and season. Predicting it helps operators redistribute bikes and plan station capacity. This project learns these patterns from historical data and compares a small number of interpretable models on the same train/test setup.

## Dataset

- **Source:** [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
- 17,379 hourly records, Jan 2011 - Dec 2012, no missing values
- **Target:** `cnt` (total rentals in that hour)
- **Inputs:** hour, month, season, year, weekday, holiday, working day, weather condition, temperature, humidity, windspeed
- `casual` and `registered` are **not** used as inputs because they add up to `cnt` (data leakage)

## Approach

1. **Feature engineering:** weekend flag and a "rush hour on a working day" flag (commuter peaks)
2. **Chronological split:** first 80% of the timeline for training, last 20% for testing (no shuffling, so the model is always tested on the future)
3. **Models compared:** Baseline (mean), Linear Regression, Decision Tree, Random Forest, Gradient Boosting
4. **Metrics:** MAE, RMSE, R², RMSLE
5. **Analysis:** permutation feature importance, error analysis by hour / weather / day type, worst predictions
6. **Optional tuning:** `--tune` runs grid search with `TimeSeriesSplit` cross-validation (training data only)

## How to run

```bash
# 1. (recommended) create a virtual environment
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac / Linux:  source .venv/bin/activate

# 2. install libraries
pip install -r requirements.txt

# 3. run everything
python bike_demand.py

# optional: tune hyper-parameters (slower)
python bike_demand.py --tune
```

The dataset downloads automatically on the first run. If your internet blocks it, download `hour.csv` manually from the UCI link above and place it in the `data/` folder.

## Project structure

```
bike-sharing-demand-prediction/
├── bike_demand.py        # the whole pipeline (load -> features -> train -> evaluate -> analyse)
├── requirements.txt      # Python libraries
├── data/                 # hour.csv goes here (auto-downloaded)
└── outputs/              # created by the script
    ├── model_comparison.csv     # metrics of all models
    ├── feature_importance.csv   # which features matter most
    ├── test_predictions.csv     # actual vs predicted on the test period
    ├── worst_predictions.csv    # biggest mistakes
    ├── results_summary.txt      # full console output of the run
    ├── best_model.joblib        # saved best model
    └── figures/                 # EDA and model plots (PNG)
```

## Results

After running, the model comparison table is in `outputs/model_comparison.csv` and all plots are in `outputs/figures/`.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib
