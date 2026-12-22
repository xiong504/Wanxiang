"""Day-ahead PV forecast with a robust daily irradiance-level correction.

The model learns how the observed daily mean irradiance (lmd_ghi) relates to the
day-ahead forecast mean (nwp_ghi) and the previous observed day.  For a forecast
day the estimated daily level gives a multiplicative correction to the original
site-level irradiance-to-power slope.  The correction strength is selected only
from chronological inner validation blocks inside the training period.
"""
import numpy as np
import pandas as pd

FEATURES = ("xm", "lm1", "ntmp")
SHRINK_GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
RIDGE = 1e-4
TRIM = 0.2
RATIO_CLIP = (0.5, 1.7)


def _fit_ridge(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Xa = np.column_stack((np.ones(len(X)), (X - mu) / sd))
    penalty = np.eye(Xa.shape[1]) * RIDGE
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(Xa.T @ Xa + penalty, Xa.T @ y)
    return coef, mu, sd


def _predict_level(model, xr):
    coef, mu, sd = model
    return float(np.concatenate(([1.0], (np.asarray(xr, dtype=float) - mu) / sd)) @ coef)


def _daily_table(data):
    """Aggregate one site into complete calendar days (96 quarter-hours)."""
    data = data.sort_values("time")
    x = data.nwp_ghi.to_numpy(dtype=float) / 1000.0
    y = (data.power_mw / data.capacity_mw).to_numpy(dtype=float)
    tmp = pd.DataFrame({
        "day": data.time.dt.normalize().to_numpy(),
        "x": x,
        "y": y,
        "lmd": data.lmd_ghi.to_numpy(dtype=float) / 1000.0,
        "ntmp": data.nwp_temp.to_numpy(dtype=float),
        "cap": data.capacity_mw.to_numpy(dtype=float),
    })
    rows = []
    for day, frame in tmp.groupby("day", sort=True):
        if len(frame) != 96:
            continue
        xa = frame.x.to_numpy(dtype=float)
        ya = frame.y.to_numpy(dtype=float)
        rows.append({
            "day": day,
            "x": xa,
            "y": ya,
            "xy": float(xa @ ya),
            "xx": float(xa @ xa),
            "lm": float(frame.lmd.mean()),
            "xm": float(xa.mean()),
            "ntmp": float(frame.ntmp.mean()),
            "cap": float(frame.cap.iloc[0]),
        })
    daily = pd.DataFrame(rows).sort_values("day").reset_index(drop=True)
    if len(daily) == 0:
        return daily
    daily["lm1"] = daily.lm.shift(1)
    contiguous = daily.day.diff().eq(pd.Timedelta(days=1))
    daily.loc[~contiguous, "lm1"] = np.nan
    return daily


def _select_shrink(daily):
    """Chronological inner validation inside the training period.

    For each inner forecast day, the level model uses only days ending seven
    days earlier (matching the 7-day history used at prediction time).  The
    worst 20% of inner days for each candidate are discarded before averaging,
    which makes the choice robust to a few unusual weather days.
    """
    n = len(daily)
    if n < 9:
        return 0.0
    losses = []
    for i in range(7, n, 8):
        fit_cut = i - 7
        if fit_cut < 2:
            continue
        train = daily.iloc[1:fit_cut]
        X = train[list(FEATURES)].to_numpy(dtype=float)
        y = train.lm.to_numpy(dtype=float)
        ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
        if ok.sum() < 2:
            continue
        model = _fit_ridge(X[ok], y[ok])
        row = daily.iloc[i]
        prev = daily.iloc[i - 1]
        if not (np.isfinite(prev.lm) and np.isfinite(row.ntmp)):
            continue
        level = _predict_level(model, [row.xm, prev.lm, row.ntmp])
        ratio = level / (row.xm + 1e-9)
        ratio = min(max(ratio, RATIO_CLIP[0]), RATIO_CLIP[1])
        prior = daily.iloc[:fit_cut]
        slope = float(prior.xy.sum() / (prior.xx.sum() + 1.0))
        base = slope * row.x
        cap = float(row.cap)
        truth = row.y * cap
        losses.append([
            100.0 * np.mean(np.abs(np.clip(base * (1.0 + s * (ratio - 1.0)), 0.0, 1.0) * cap - truth) / cap)
            for s in SHRINK_GRID
        ])
    if not losses:
        return 0.0
    losses = np.asarray(losses, dtype=float)
    keep = max(1, int(len(losses) * (1.0 - TRIM)))
    trimmed = np.sort(losses, axis=0)[:keep].mean(axis=0)
    return float(SHRINK_GRID[int(np.argmin(trimmed))])


def fit(train):
    models = {}
    for site, data in train.groupby("site"):
        data = data.sort_values("time")
        x = data.nwp_ghi.to_numpy(dtype=float) / 1000.0
        y = (data.power_mw / data.capacity_mw).to_numpy(dtype=float)
        prior = float((x @ y) / (x @ x + 1.0))
        daily = _daily_table(data)
        if len(daily) == 0:
            models[site] = {"level": None, "prior": prior, "shrink": 0.0}
            continue
        X = daily[list(FEATURES)].to_numpy(dtype=float)
        target = daily.lm.to_numpy(dtype=float)
        ok = np.isfinite(X).all(axis=1) & np.isfinite(target)
        level = _fit_ridge(X[ok], target[ok]) if ok.sum() >= 2 else None
        shrink = _select_shrink(daily) if level is not None else 0.0
        models[site] = {"level": level, "prior": prior, "shrink": shrink}
    return models


def predict(models, history, forecast):
    model = models[forecast.site.iloc[0]]
    history = history.sort_values("time")
    x = forecast.nwp_ghi.to_numpy(dtype=float) / 1000.0
    cap = forecast.capacity_mw.to_numpy(dtype=float)
    fraction = model["prior"] * x
    level_model = model["level"]
    if level_model is not None and len(history) >= 96:
        lm_prev = float(history.lmd_ghi.to_numpy(dtype=float)[-96:].mean() / 1000.0)
        level = _predict_level(level_model, [float(x.mean()), lm_prev, float(forecast.nwp_temp.to_numpy(dtype=float).mean())])
        ratio = level / (float(x.mean()) + 1e-9)
        ratio = min(max(ratio, RATIO_CLIP[0]), RATIO_CLIP[1])
        fraction = fraction * (1.0 + model["shrink"] * (ratio - 1.0))
    return np.clip(fraction, 0.0, 1.0) * cap
