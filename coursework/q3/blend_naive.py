"""Baseline plus yesterday's power: a blend whose weight is chosen inside the training period."""
import numpy as np
import pandas as pd

import baseline

WEIGHT_GRID = np.round(np.arange(0.0, 0.81, 0.05), 2)


def _inner_blocks(train):
    """Yield (site, day, history, truth) for non-overlapping 8-day blocks inside train only."""
    for site, data in train.groupby("site"):
        data = data.sort_values("time")
        end = data.time.max().normalize()
        day = data.time.min().normalize() + pd.Timedelta(days=7)
        while day <= end:
            history = data[data.time.between(day - pd.Timedelta(days=7), day, inclusive="left")]
            truth = data[data.time.between(day, day + pd.Timedelta(days=1), inclusive="left")]
            if len(history) == 672 and len(truth) == 96:
                yield site, day, history, truth
            day += pd.Timedelta(days=8)


def fit(train):
    """Choose one shared weight by rolling validation inside train; no validation window is used."""
    blocks = list(_inner_blocks(train))
    if not blocks:
        return {"baseline": baseline.fit(train), "weight": 0.0,
                "inner_nmae": float("nan"), "blocks": 0}
    losses = {float(weight): [] for weight in WEIGHT_GRID}
    for site, day, history, truth in blocks:
        # The baseline used for an inner block is fit only on train data before that block.
        weather = baseline.fit(train[train.time < day])
        forecast = truth[["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]]
        base = baseline.predict(weather, history, forecast)
        naive = history.power_mw.to_numpy()[-96:]
        truth_power = truth.power_mw.to_numpy()
        capacity = truth.capacity_mw.to_numpy()
        for weight in WEIGHT_GRID:
            prediction = (1.0 - weight) * base + weight * naive
            losses[float(weight)].append(
                np.mean(np.abs(prediction - truth_power) / capacity) * 100.0)
    weight = min(WEIGHT_GRID, key=lambda w: np.mean(losses[float(w)]))
    return {"baseline": baseline.fit(train), "weight": float(weight),
            "inner_nmae": float(np.mean(losses[float(weight)])), "blocks": len(blocks)}


def predict(models, history, forecast):
    weather = models["baseline"]
    weight = models["weight"]
    base = baseline.predict(weather, history, forecast)
    history = history.sort_values("time")
    naive = history.power_mw.to_numpy()[-96:]
    prediction = (1.0 - weight) * base + weight * naive
    return np.clip(prediction, 0.0, forecast.capacity_mw.to_numpy())
