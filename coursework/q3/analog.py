"""Estimate a PV gain from similar training days; return one frozen day-ahead forecast."""
import numpy as np


def weather_features(ghi, temperature):
    daylight = (ghi > 0).sum(axis=-1)
    return np.stack((ghi.sum(axis=-1) / np.maximum(daylight, 1),
                     daylight, temperature.mean(axis=-1)), axis=-1)


def observed_gain(ghi, power):
    # Regularize dark days toward a nominal gain of one.
    return ((ghi * power).sum(axis=-1) + 1) / ((ghi * ghi).sum(axis=-1) + 1)


def weighted_median(values, weights):
    order = np.argsort(values)
    index = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    return values[order[index]]


def _fit_analogs(train):
    models = {}
    for site, frame in train.groupby("site"):
        frame = frame.sort_values("time")
        # The course package provides complete, consecutive 96-point days per site.
        days = frame.time.dt.normalize()
        counts = days.value_counts()
        if (counts != 96).any() or (counts.index.max() - counts.index.min()).days + 1 != len(counts):
            raise ValueError("Training requires complete consecutive calendar days")
        x = frame.nwp_ghi.to_numpy().reshape(-1, 96) / 1000
        temp = frame.nwp_temp.to_numpy().reshape(-1, 96)
        y = (frame.power_mw / frame.capacity_mw).to_numpy().reshape(-1, 96)
        gains = observed_gain(x, y)
        # Drop the first seven targets for both variants to keep training cases identical.
        week = np.lib.stride_tricks.sliding_window_view(gains[:-1], 7)
        features = np.column_stack((weather_features(x, temp)[7:], week[:, -1], week.mean(axis=1)))
        scale = features.std(axis=0)
        models[site] = (features, np.where(scale > 1e-8, scale, 1), x[7:], y[7:])
    return models


def analog_forecast(models, history, forecast, *, use_history):
    features, scale, train_x, train_y = models[forecast.site.iloc[0]]
    x = forecast.nwp_ghi.to_numpy() / 1000
    query = weather_features(x, forecast.nwp_temp.to_numpy())
    if use_history:
        past = history.sort_values("time")
        past_x = past.nwp_ghi.to_numpy().reshape(7, 96) / 1000
        past_y = (past.power_mw / past.capacity_mw).to_numpy().reshape(7, 96)
        gains = observed_gain(past_x, past_y)
        query = np.append(query, [gains[-1], gains.mean()])
    dims = len(query)
    distances = np.sum(((features[:, :dims] - query) / scale[:dims]) ** 2, axis=1)
    k = max(1, round(np.sqrt(len(features))))
    neighbors = np.argsort(distances, kind="stable")[:k]
    nx, ny = train_x[neighbors], train_y[neighbors]
    lit = nx > 0
    if not lit.any():
        return np.zeros_like(x)
    # The weighted median of y/x, with weights x, minimizes sum |y - gain*x|.
    ratios, weights = ny[lit] / nx[lit], nx[lit]
    gain = weighted_median(ratios, weights)
    return np.clip(gain * x, 0, 1) * forecast.capacity_mw.to_numpy()


def fit(train):
    analogs = _fit_analogs(train)
    models = {}
    for site, frame in train.groupby("site"):
        frame = frame.sort_values("time")
        x = frame.nwp_ghi.to_numpy() / 1000
        y = (frame.power_mw / frame.capacity_mw).to_numpy()
        n_days = len(frame) // 96
        cut = max(8, int(0.65 * n_days)) * 96
        weight = 0.0
        if cut < len(frame):
            # Fit candidates before the internal cutoff, calibrate on later days.
            inner = _fit_analogs(frame.iloc[:cut])
            slope = (x[:cut] @ y[:cut]) / (x[:cut] @ x[:cut] + 1)
            differences = []
            for j in range(cut, len(frame), 96):
                day = frame.iloc[j:j + 96]
                forecast = day[["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]]
                pred = analog_forecast(inner, frame.iloc[j-672:j], forecast, use_history=True)
                differences.extend(pred / forecast.capacity_mw.to_numpy() - np.clip(slope*x[j:j+96], 0, 1))
            diff = np.asarray(differences)
            valid = np.abs(diff) > 1e-12
            if valid.any():
                residual = y[cut:] - np.clip(slope * x[cut:], 0, 1)
                weight = np.clip(weighted_median(residual[valid] / diff[valid], np.abs(diff[valid])), 0, 1)
        models[site] = (analogs[site], (x @ y) / (x @ x + 1), weight)
    return models


def predict(models, history, forecast):
    site = forecast.site.iloc[0]
    analog, slope, weight = models[site]
    weather = np.clip(slope * forecast.nwp_ghi.to_numpy() / 1000, 0, 1) * forecast.capacity_mw.to_numpy()
    local = analog_forecast({site: analog}, history, forecast, use_history=True)
    return weather + weight * (local - weather)
