"""Chronological local evaluation. Run from this directory with python evaluate.py."""
import numpy as np
import pandas as pd

import baseline
import analog
import solution
import blend_naive
from run import load


def evaluate(data, start):
    train = data[data.time < start]
    weather = baseline.fit(train)
    corrected = solution.fit(train)
    models = analog.fit(train)
    blend_models = blend_naive.fit(train)
    analogs = {site: model[0] for site, model in models.items()}
    rows = []
    for site, site_data in data.groupby("site"):
        site_train = train[train.site == site]
        daily_ghi = site_train.groupby(site_train.time.dt.normalize()).nwp_ghi.mean()
        change_threshold = daily_ghi.diff().abs().median()
        for block in range(4):
            day = start + pd.Timedelta(days=8 * block + 7)
            history = site_data[site_data.time.between(day - pd.Timedelta(days=7),
                                                       day, inclusive="left")]
            truth = site_data[site_data.time.between(day, day + pd.Timedelta(days=1),
                                                     inclusive="left")]
            forecast = truth[["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]]
            assert len(history) == 672 and len(forecast) == 96
            predictions = {
                "SeasonalNaive": history.power_mw.to_numpy()[-96:],
                "weather_only": baseline.predict(weather, history, forecast),
                "with_history": solution.predict(corrected, history, forecast),
                "analog_weather": analog.analog_forecast(analogs, history, forecast, use_history=False),
                "analog_history": analog.analog_forecast(analogs, history, forecast, use_history=True),
                "blend": analog.predict(models, history, forecast),
                "blend_naive": blend_naive.predict(blend_models, history, forecast),
            }
            change = abs(forecast.nwp_ghi.mean() - history.nwp_ghi.iloc[-96:].mean())
            row = {"window_start": start.date(), "site": site, "day": day.date(),
                   "forecast_change": "large" if change > change_threshold else "small",
                   "blend_weight": blend_models["weight"]}
            for name, prediction in predictions.items():
                assert prediction.shape == (96,) and np.isfinite(prediction).all()
                row[name] = 100 * np.mean(np.abs(prediction - truth.power_mw.to_numpy())
                                          / truth.capacity_mw.to_numpy())
            rows.append(row)
    return rows


if __name__ == "__main__":
    data = load("train.csv").sort_values(["site", "time"])
    starts = pd.to_datetime(["2025-03-01", "2025-06-01", "2025-09-01", "2025-11-30"])
    cases = pd.DataFrame([row for start in starts for row in evaluate(data, start)])
    cases.to_csv("validation_cases.csv", index=False, float_format="%.8f")
    scores = ["SeasonalNaive", "weather_only", "with_history", "analog_weather", "analog_history", "blend", "blend_naive"]
    print(cases.groupby("window_start")[scores].mean().round(4).to_string())
    official = cases[cases.window_start == starts[-1].date()]
    print(official.groupby("site")[scores].mean().round(4).to_string())
    print(official.groupby("forecast_change")[scores].agg(["mean", "count"]).round(4).to_string())
    print(official.assign(delta=official.with_history - official.weather_only)
          .sort_values("delta").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("blend_naive weights (chosen inside each training period):")
    print(cases.groupby("window_start").blend_weight.first().to_string())
    print("blend_naive vs weather_only:")
    cases = cases.assign(blend_delta=cases.blend_naive - cases.weather_only)
    print(cases.groupby("window_start")[["weather_only", "blend_naive", "blend_delta"]].mean().round(4).to_string())
    print(cases.groupby("site")[["weather_only", "blend_naive", "blend_delta"]].mean().round(4).to_string())
    print("blend_naive improved %d/%d" % ((cases.blend_delta < 0).sum(), len(cases)))

