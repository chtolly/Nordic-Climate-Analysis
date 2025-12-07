#this module handles Roros temperature prediction using ML models
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests
import datetime

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


#load dataframe
def load_df(path="weather_2024.csv"):
    return pd.read_csv(path, parse_dates=["time"])


#prepare the dataset for roros prediction
def prepare_roros_dataset(finaldf):

    roros = finaldf[finaldf["city"] == "Roros"].copy()
    others = finaldf[finaldf["city"] != "Roros"].copy()

    features = others.pivot_table(
        index="time",
        columns="city",
        values=[
            "temperature_2m_min",
            "temperature_2m_max",
            "precipitation_sum",
            "avg_2m_temp",
            "temp_range",
        ],
    )

    # Flatten multi-index
    features.columns = [f"{metric}_{city}" for metric, city in features.columns]

    labels = (
        roros[["time", "avg_2m_temp"]]
        .rename(columns={"avg_2m_temp": "roros_avg_temp"})
        .set_index("time")
    )

    dataset = features.join(labels, how="inner")
    dataset.dropna(inplace=True)

    X = dataset.drop(columns=["roros_avg_temp"])
    y = dataset["roros_avg_temp"]

    return X, y


#train random forest model
def train_rf(X_train, y_train):
    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)
    return model


#evaluate model
def evaluate_model(model, X_test, y_test):

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    # Plot actual vs predicted
    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, preds, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()], "r--")
    plt.xlabel("Actual Røros Temperature (°C)")
    plt.ylabel("Predicted Røros Temperature (°C)")
    plt.title("Actual vs Predicted Røros Temperature (2024)")
    plt.grid(True)
    plt.show()

    return preds, mae, rmse, r2


#check feature importance
def compute_feature_importance(model, X):

    importances = model.feature_importances_

    df = pd.DataFrame({"feature": X.columns, "importance": importances})

    def clean(col):
        city = col.split("_")[-1]
        if "avg_2m_temp" in col:
            metric = "Avg Temp"
        elif "temperature_2m_min" in col:
            metric = "Min Temp"
        elif "temperature_2m_max" in col:
            metric = "Max Temp"
        elif "precipitation_sum" in col:
            metric = "Precipitation"
        elif "temp_range" in col:
            metric = "Temp Range"
        else:
            metric = "Other"
        return f"{city} – {metric}"

    df["readable"] = df["feature"].apply(clean)
    df = df.sort_values("importance", ascending=False)

    # Plot
    plt.figure(figsize=(10, 6))
    plt.barh(df["readable"].head(15), df["importance"].head(15))
    plt.gca().invert_yaxis()
    plt.title("Top 15 Feature Importances – Røros Model")
    plt.xlabel("Importance")
    plt.show()

    return df


#sensitivity analysis- changing RF parameters
def sensitivity_analysis(X_train, y_train, X_test, y_test):

    tests = [
        {"n_estimators": 100, "max_depth": None},
        {"n_estimators": 300, "max_depth": None},
        {"n_estimators": 500, "max_depth": None},
        {"n_estimators": 300, "max_depth": 10},
    ]
    labels = []     # FIX: create labels list
    mae_vals = []   # FIX: create MAE list
    r2_vals = [] 

    results = []

    for p in tests:
        m = RandomForestRegressor(
            n_estimators=p["n_estimators"],
            max_depth=p["max_depth"],
            random_state=42
        )
        m.fit(X_train, y_train)
        preds = m.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
    
        labels.append(f"{p['n_estimators']} trees\nmax_depth={p['max_depth']}")
        mae_vals.append(mae)
        r2_vals.append(r2)


        results.append({
            "n_estimators": p["n_estimators"],
            "max_depth": p["max_depth"],
            "MAE": mae,
            "R2": r2,
        })

    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(10,5))
    plt.bar(x - width/2, mae_vals, width, label="MAE")
    plt.bar(x + width/2, r2_vals, width, label="R²")

    plt.xticks(x, labels, rotation=45)
    plt.title("Random Forest Sensitivity Analysis")
    plt.xlabel("Model settings")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.show()

    return pd.DataFrame(results)


#other models for comparison
def train_additional_models(X_train, y_train, X_test, y_test):

    out = {}

    # Linear Regression
    lin = LinearRegression()
    lin.fit(X_train, y_train)
    pred = lin.predict(X_test)
    out["Linear Regression"] = {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
    }

    # Gradient Boosting
    gb = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42
    )
    gb.fit(X_train, y_train)
    pred = gb.predict(X_test)
    out["Gradient Boosting"] = {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
    }

    return out


#fetching real time data for prediction
def fetch_realtime_daily(lat, lon):

    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&daily="
        f"temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=auto"
    )

    d = requests.get(url).json()["daily"]

    tmax = d["temperature_2m_max"][0]
    tmin = d["temperature_2m_min"][0]
    precip = d["precipitation_sum"][0]

    avg = (tmax + tmin) / 2
    tr = tmax - tmin

    return tmin, tmax, precip, avg, tr


def realtime_predict(model, X_template, cities):

    rt = {}
    for city in cities:
        lat, lon = cities[city]
        tmin, tmax, precip, avg, tr = fetch_realtime_daily(lat, lon)

        rt[f"temperature_2m_min_{city}"] = tmin
        rt[f"temperature_2m_max_{city}"] = tmax
        rt[f"precipitation_sum_{city}"] = precip
        rt[f"avg_2m_temp_{city}"] = avg
        rt[f"temp_range_{city}"] = tr

    row = [rt[col] for col in X_template.columns]
    row = np.array(row).reshape(1, -1)

    pred = model.predict(row)[0]
    return pred


#compraing from yr.no(MET norway)
def fetch_yrno_temp(lat, lon):

    url = f"https://api.met.no/weatherapi/locationforecast/2.0/compact?lat={lat}&lon={lon}"

    headers = {
        "User-Agent": "GRA4152-StudentProject/1.0 student@example.com"
    }

    resp = requests.get(url, headers=headers).json()
    today = datetime.datetime.utcnow().date()

    temps = []

    for entry in resp["properties"]["timeseries"]:
        ts = entry["time"]
        d = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00")).date()

        if d == today:
            temp = entry["data"]["instant"]["details"].get("air_temperature")
            if temp is not None:
                temps.append(temp)

    if not temps:
        return None

    return sum(temps) / len(temps)


#main function
def run_roros():

    df = load_df()
    X, y = prepare_roros_dataset(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Base model
    model = train_rf(X_train, y_train)
    preds, mae, rmse, r2 = evaluate_model(model, X_test, y_test)

    # Feature importance
    feat_imp = compute_feature_importance(model, X)

    # Sensitivity analysis
    sensitivity = sensitivity_analysis(X_train, y_train, X_test, y_test)

    # Additional models
    add_models = train_additional_models(X_train, y_train, X_test, y_test)

    # Real-time prediction
    cities = {
        "Oslo": (59.91, 10.75),
        "Stockholm": (59.33, 18.06),
        "Copenhagen": (55.68, 12.57),
        "Helsinki": (60.17, 24.94),
        "Reykjavik": (64.14, -21.94),
    }
    realtime_pred = realtime_predict(model, X, cities)

    # yr.no comparison
    yrno_temp = fetch_yrno_temp(62.5747, 11.3841)

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "feature_importance": feat_imp,
        "sensitivity": sensitivity,
        "additional_models": add_models,
        "realtime_pred": realtime_pred,
        "yrno_temp": yrno_temp,
    }



if __name__ == "__main__":

    out = run_roros()

    print("\n Røros 2024 Prediction Accuracy Check")
    print(f"MAE: {out['mae']:.2f} °C")
    print(f"RMSE: {out['rmse']:.2f} °C")
    print(f"R² score: {out['r2']:.3f}")

    print("\nFEATURE IMPORTANCE (Top 10)")
    print(out["feature_importance"].head(10))

    print("\n Random Forest Sensitivity Test ")
    print(out["sensitivity"])

    print("\n Additional Models")
    for m in out["additional_models"]:
        print(m, "→", out["additional_models"][m])

    print("\nPredicted Røros temperature today:",
          f"{out['realtime_pred']:.2f} °C")

    if out["yrno_temp"] is None:
        print("\nCould not fetch yr.no temperature today.")
    else:
        print("\nyr.no official forecast for Røros today:",
              f"{out['yrno_temp']:.2f} °C")

        diff = out["realtime_pred"] - out["yrno_temp"]
        print("Difference (ML - yr.no):", f"{diff:.2f} °C")
