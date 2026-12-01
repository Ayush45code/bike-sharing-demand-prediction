


import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save figures to files; no pop-up windows needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
DATA_FILE = DATA_DIR / "hour.csv"
UCI_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

RANDOM_STATE = 42
TEST_FRACTION = 0.20  # last 20% of the timeline is kept aside for testing
TARGET = "cnt"        # total rentals in that hour

# Features used by the models (all easy to explain)
FEATURES = [
    "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "hum", "windspeed", "is_weekend", "rush_hour_workday",
]
# Linear Regression needs these treated as categories (one-hot), the rest as numbers
CATEGORICAL = ["season", "mnth", "weekday", "hr", "weathersit"]
NUMERIC = ["yr", "holiday", "workingday", "temp", "hum", "windspeed",
           "is_weekend", "rush_hour_workday"]

WEATHER_LABELS = {1: "Clear / partly cloudy", 2: "Mist / cloudy",
                  3: "Light rain / snow", 4: "Heavy rain / snow"}

PARAM_GRIDS = {  # only used with --tune (kept small so it finishes in a few minutes)
    "Decision Tree": {"max_depth": [6, 8, 10, 12], "min_samples_leaf": [2, 5, 10]},
    "Random Forest": {"max_depth": [12, 20, None], "min_samples_leaf": [1, 3]},
    "Gradient Boosting": {"learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
}

plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

LOG_LINES = []  # everything printed is also saved to outputs/results_summary.txt


def log(text=""):
    print(text)
    LOG_LINES.append(str(text))


def section(title):
    log("\n" + "=" * 72)
    log(title)
    log("=" * 72)


def save_fig(name):
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    log(f"  saved figure -> outputs/figures/{name}")


# ----------------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------------
def download_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"hour.csv not found. Downloading dataset from UCI:\n  {UCI_URL}")
    try:
        request = urllib.request.Request(UCI_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            member = next(n for n in archive.namelist() if n.lower().endswith("hour.csv"))
            DATA_FILE.write_bytes(archive.read(member))
        print(f"  saved -> {DATA_FILE}")
    except Exception as error:  # network problem, blocked site, etc.
        sys.exit(
            f"\nCould not download the dataset automatically ({error}).\n"
            "Please download it manually:\n"
            "  1. Open https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset\n"
            "  2. Download and extract the zip\n"
            f"  3. Copy 'hour.csv' into: {DATA_DIR}\n"
            "Then run this script again."
        )


def load_data():
    if not DATA_FILE.exists():
        download_dataset()
    return pd.read_csv(DATA_FILE, parse_dates=["dteday"])


def check_data(df):
    section("1. DATA OVERVIEW")
    log(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
    log(f"Date range: {df['dteday'].min().date()} to {df['dteday'].max().date()}")
    log(f"Missing values: {int(df.isna().sum().sum())}")
    log(f"Target '{TARGET}' (rentals per hour): mean={df[TARGET].mean():.1f}, "
        f"median={df[TARGET].median():.0f}, std={df[TARGET].std():.1f}, "
        f"min={df[TARGET].min()}, max={df[TARGET].max()}")
    log("Note: 'casual' and 'registered' are NOT used as inputs because "
        "casual + registered = cnt (that would leak the answer).")


# ----------------------------------------------------------------------------
# 2. Feature engineering
# ----------------------------------------------------------------------------
def build_features(df):
    df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)
    df["datetime"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    # weekday: 0 = Sunday ... 6 = Saturday in this dataset
    df["is_weekend"] = df["weekday"].isin([0, 6]).astype(int)
    # commuting peaks (morning 7-9, evening 16-19) matter only on working days
    rush = df["hr"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)
    df["rush_hour_workday"] = rush * df["workingday"]
    # human-readable versions, used only for plots (dataset stores them scaled)
    df["temp_c"] = df["temp"] * 41          # normalised by 41 C
    df["hum_pct"] = df["hum"] * 100         # normalised by 100
    df["wind_kmh"] = df["windspeed"] * 67   # normalised by 67
    return df


# ----------------------------------------------------------------------------
# 3. Exploratory plots
# ----------------------------------------------------------------------------
def make_eda_plots(df):
    section("2. EXPLORATORY DATA ANALYSIS (figures)")

    # (a) demand by hour: working day vs non-working day
    plt.figure(figsize=(8, 4.5))
    for flag, label, color in [(1, "Working day", "tab:blue"), (0, "Weekend / holiday", "tab:orange")]:
        plt.plot(df[df["workingday"] == flag].groupby("hr")[TARGET].mean(),
                 marker="o", label=label, color=color)
    plt.xlabel("Hour of day"); plt.ylabel("Average rentals per hour")
    plt.title("Rental demand by hour of day"); plt.xticks(range(0, 24, 2)); plt.legend()
    save_fig("eda_1_demand_by_hour.png")

    # (b) demand vs temperature
    plt.figure(figsize=(8, 4.5))
    plt.scatter(df["temp_c"], df[TARGET], s=4, alpha=0.15, color="tab:gray")
    binned = df.groupby(df["temp_c"].round())[TARGET].mean()
    plt.plot(binned.index, binned.values, color="tab:red", lw=2, label="Average per 1 C")
    plt.xlabel("Temperature (C)"); plt.ylabel("Rentals per hour")
    plt.title("Rental demand vs temperature"); plt.legend()
    save_fig("eda_2_demand_vs_temperature.png")

    # (c) demand by weather condition
    plt.figure(figsize=(8, 4.5))
    weather = df.groupby("weathersit")[TARGET].mean()
    plt.bar([WEATHER_LABELS[i] for i in weather.index], weather.values, color="tab:green")
    plt.ylabel("Average rentals per hour"); plt.title("Rental demand by weather condition")
    plt.xticks(rotation=15)
    save_fig("eda_3_demand_by_weather.png")

    # (d) monthly pattern, 2011 vs 2012 (seasonality + yearly growth)
    plt.figure(figsize=(8, 4.5))
    monthly = df.groupby(["yr", "mnth"])[TARGET].mean().unstack(0)
    plt.plot(monthly.index, monthly[0], marker="o", label="2011")
    plt.plot(monthly.index, monthly[1], marker="o", label="2012")
    plt.xlabel("Month"); plt.ylabel("Average rentals per hour"); plt.xticks(range(1, 13))
    plt.title("Monthly demand: 2011 vs 2012"); plt.legend()
    save_fig("eda_4_monthly_demand.png")

    # (e) correlation heatmap
    cols = [TARGET, "temp", "hum", "windspeed", "hr", "workingday", "holiday", "weathersit"]
    corr = df[cols].corr()
    plt.figure(figsize=(7, 6))
    plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.xticks(range(len(cols)), cols, rotation=45, ha="right"); plt.yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(); plt.grid(False); plt.title("Correlation heatmap")
    save_fig("eda_5_correlation_heatmap.png")

    best_hour = df.groupby("hr")[TARGET].mean().idxmax()
    log(f"  Busiest hour on average: {best_hour}:00 | corr(temp, cnt) = {corr.loc['temp', TARGET]:.2f}")


# ----------------------------------------------------------------------------
# 4. Train / test split (chronological)
# ----------------------------------------------------------------------------
def chronological_split(df, test_fraction):
    section("3. CHRONOLOGICAL TRAIN / TEST SPLIT")
    split_at = int(len(df) * (1 - test_fraction))
    train, test = df.iloc[:split_at].copy(), df.iloc[split_at:].copy()
    log(f"Train: {len(train):,} rows  ({train['datetime'].min().date()} to {train['datetime'].max().date()})")
    log(f"Test : {len(test):,} rows  ({test['datetime'].min().date()} to {test['datetime'].max().date()})")
    log("The model is trained on the past and tested on the future (no shuffling), "
        "like real forecasting.")
    return train, test


# ----------------------------------------------------------------------------
# 5. Models
# ----------------------------------------------------------------------------
def get_models():
    linear_preprocess = ColumnTransformer([
        ("categories", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
        ("numbers", StandardScaler(), NUMERIC),
    ])
    return {
        "Baseline (mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": Pipeline([("prep", linear_preprocess), ("model", LinearRegression())]),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=5,
                                               random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=2, n_jobs=-1,
                                               random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.1,
                                                       max_depth=4, subsample=0.8,
                                                       random_state=RANDOM_STATE),
    }


def tune_models(models, X_train, y_train):
    """Optional: grid search using time-aware cross-validation (training data only)."""
    section("3b. HYPER-PARAMETER TUNING (TimeSeriesSplit, 5 folds)")
    cv = TimeSeriesSplit(n_splits=5)
    for name, grid in PARAM_GRIDS.items():
        search = GridSearchCV(models[name], grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
        search.fit(X_train, y_train)
        models[name] = search.best_estimator_
        log(f"  {name}: best params = {search.best_params_} (CV MAE = {-search.best_score_:.2f})")
    return models


def evaluate(y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)  # rentals cannot be negative
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        "RMSLE": float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2))),
    }


def train_and_evaluate(models, X_train, y_train, X_test, y_test):
    section("4. MODEL TRAINING AND COMPARISON (on unseen test period)")
    rows, predictions = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = np.clip(model.predict(X_test), 0, None)
        predictions[name] = pred
        rows.append({"Model": name, **evaluate(y_test, pred)})
    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    log(results.round(3).to_string(index=False))
    log("\nMAE/RMSE/RMSLE: lower is better.  R2: closer to 1 is better.")
    return results, predictions


def plot_model_comparison(results):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, metric in zip(axes, ["MAE", "RMSE", "RMSLE"]):
        ordered = results.sort_values(metric, ascending=False)
        ax.barh(ordered["Model"], ordered[metric], color="tab:blue")
        ax.set_title(f"{metric} (lower is better)")
    save_fig("model_1_comparison.png")


# ----------------------------------------------------------------------------
# 6. Best-model analysis
# ----------------------------------------------------------------------------
def plot_predictions(test, y_pred, best_name):
    # actual vs predicted
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(test[TARGET], y_pred, s=6, alpha=0.3)
    top = max(test[TARGET].max(), y_pred.max())
    plt.plot([0, top], [0, top], color="tab:red", lw=1.5, label="Perfect prediction")
    plt.xlabel("Actual rentals"); plt.ylabel("Predicted rentals")
    plt.title(f"Actual vs predicted ({best_name})"); plt.legend()
    save_fig("model_2_actual_vs_predicted.png")

    # last 14 days of the test period
    recent = test["datetime"] >= test["datetime"].max() - pd.Timedelta(days=14)
    plt.figure(figsize=(11, 4.5))
    plt.plot(test.loc[recent, "datetime"], test.loc[recent, TARGET], label="Actual", lw=1.5)
    plt.plot(test.loc[recent, "datetime"], y_pred[recent.values], label="Predicted", lw=1.5, alpha=0.85)
    plt.xlabel("Date"); plt.ylabel("Rentals per hour"); plt.xticks(rotation=30)
    plt.title(f"Last 14 days of the test period ({best_name})"); plt.legend()
    save_fig("model_3_last_14_days.png")


def feature_importance(model, X_test, y_test, best_name):
    section("5. WHICH FEATURES MATTER MOST? (permutation importance)")
    result = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE,
                                    scoring="neg_mean_absolute_error", n_jobs=-1)
    importance = (pd.DataFrame({"Feature": X_test.columns,
                                "MAE_increase_when_shuffled": result.importances_mean})
                  .sort_values("MAE_increase_when_shuffled", ascending=False).reset_index(drop=True))
    importance.to_csv(OUT_DIR / "feature_importance.csv", index=False)
    log(f"Model: {best_name}. Higher = the model relies on this feature more.")
    log(importance.head(8).round(3).to_string(index=False))

    plt.figure(figsize=(8, 5))
    top = importance.head(10).iloc[::-1]
    plt.barh(top["Feature"], top["MAE_increase_when_shuffled"], color="tab:purple")
    plt.xlabel("Increase in MAE when the feature is shuffled")
    plt.title(f"Feature importance ({best_name})")
    save_fig("model_4_feature_importance.png")
    return importance


def error_analysis(test, y_pred, best_name):
    section("6. ERROR ANALYSIS")
    analysis = test[["datetime", "hr", "workingday", "weathersit", "temp_c", TARGET]].copy()
    analysis["predicted"] = y_pred
    analysis["error"] = analysis["predicted"] - analysis[TARGET]
    analysis["abs_error"] = analysis["error"].abs()

    by_hour = analysis.groupby("hr")["abs_error"].mean()
    by_weather = analysis.groupby("weathersit")["abs_error"].mean()
    by_day_type = analysis.groupby("workingday")["abs_error"].mean()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(by_hour.index, by_hour.values, color="tab:orange")
    axes[0].set_xlabel("Hour of day"); axes[0].set_ylabel("Mean absolute error"); axes[0].set_title("Error by hour")
    axes[1].bar([WEATHER_LABELS[i] for i in by_weather.index], by_weather.values, color="tab:green")
    axes[1].tick_params(axis="x", rotation=20); axes[1].set_title("Error by weather")
    axes[2].hist(analysis["error"], bins=50, color="tab:gray")
    axes[2].axvline(0, color="tab:red"); axes[2].set_xlabel("Predicted - actual")
    axes[2].set_title("Residual distribution")
    fig.suptitle(f"Error analysis ({best_name})")
    save_fig("model_5_error_analysis.png")

    rounding = {"temp_c": 1, "predicted": 1, "error": 1, "abs_error": 1}
    worst = analysis.sort_values("abs_error", ascending=False).head(15)
    worst.round(rounding).to_csv(OUT_DIR / "worst_predictions.csv", index=False)

    log(f"Hardest hour to predict: {by_hour.idxmax()}:00 (MAE {by_hour.max():.1f}); "
        f"easiest: {by_hour.idxmin()}:00 (MAE {by_hour.min():.1f})")
    log("MAE by weather: " + ", ".join(f"{WEATHER_LABELS[i]} = {v:.1f}" for i, v in by_weather.items()))
    log(f"MAE on working days = {by_day_type.get(1, float('nan')):.1f}, "
        f"weekends/holidays = {by_day_type.get(0, float('nan')):.1f}")
    log(f"Bias (mean of predicted - actual) = {analysis['error'].mean():.1f} rentals/hour")
    log("Largest mistakes saved to outputs/worst_predictions.csv")
    analysis.round(rounding).to_csv(OUT_DIR / "test_predictions.csv", index=False)


def demo_prediction(model):
    """Example of using the trained model on one made-up hour."""
    example = pd.DataFrame([{
        "season": 3, "yr": 1, "mnth": 7, "hr": 8, "holiday": 0, "weekday": 2, "workingday": 1,
        "weathersit": 1, "temp": 0.6, "hum": 0.5, "windspeed": 0.15,
        "is_weekend": 0, "rush_hour_workday": 1,
    }])[FEATURES]
    value = float(np.clip(model.predict(example)[0], 0, None))
    log(f"\nDemo: working-day 8 AM in July, clear sky, ~25 C -> predicted rentals: {value:.0f}")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Bike sharing demand prediction")
    parser.add_argument("--tune", action="store_true",
                        help="tune hyper-parameters with TimeSeriesSplit grid search (slower)")
    parser.add_argument("--test-fraction", type=float, default=TEST_FRACTION,
                        help="fraction of the latest data kept for testing (default 0.20)")
    return parser.parse_args()


def main():
    args = parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    check_data(df)
    df = build_features(df)
    make_eda_plots(df)

    train, test = chronological_split(df, args.test_fraction)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    models = get_models()
    if args.tune:
        models = tune_models(models, X_train, y_train)

    results, predictions = train_and_evaluate(models, X_train, y_train, X_test, y_test)
    results.round(4).to_csv(OUT_DIR / "model_comparison.csv", index=False)
    plot_model_comparison(results)

    best_name = results.iloc[0]["Model"]
    best_model = models[best_name]
    best_pred = predictions[best_name]
    baseline_mae = results.loc[results["Model"] == "Baseline (mean)", "MAE"].iloc[0]
    best_mae = results.iloc[0]["MAE"]
    log(f"\nBest model (lowest RMSE): {best_name}")
    log(f"MAE improved from {baseline_mae:.1f} (baseline) to {best_mae:.1f} "
        f"({(1 - best_mae / baseline_mae) * 100:.0f}% lower).")

    plot_predictions(test, best_pred, best_name)
    feature_importance(best_model, X_test, y_test, best_name)
    error_analysis(test, best_pred, best_name)
    demo_prediction(best_model)

    joblib.dump(best_model, OUT_DIR / "best_model.joblib")
    (OUT_DIR / "results_summary.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")
    print("\nDone. All results are in the 'outputs' folder.")


if __name__ == "__main__":
    main()
