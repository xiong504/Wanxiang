"""Day-ahead PV forecast with a site-specific correction from the last seven days."""
import numpy as np


def daily_gain(irradiance, power_fraction, baseline):
    """Estimate each day's power/irradiance slope, shrunk toward the site baseline."""
    return (np.sum(irradiance * power_fraction, axis=-1) + baseline) / (
        np.sum(irradiance ** 2, axis=-1) + 1.0
    )


def fit(train):
    models = {}
    for site, data in train.groupby("site"):
        data = data.sort_values("time")
        x = data.nwp_ghi.to_numpy() / 1000
        y = (data.power_mw / data.capacity_mw).to_numpy()
        baseline = (x @ y) / (x @ x + 1.0)
        # Each training forecast uses complete preceding calendar days only.
        days = data.time.dt.normalize()
        daily = data.assign(xy=x * y, xx=x * x).groupby(days).agg(
            xy=("xy", "sum"), xx=("xx", "sum"), count=("xx", "size")
        ).asfreq("D")
        daily = daily.where(daily["count"] == 96)
        deviation = (daily.xy + baseline) / (daily.xx + 1.0) - baseline
        previous = deviation.shift(1)
        weekly = previous.rolling(7).mean()
        valid = weekly.notna() & deviation.notna()
        features = np.column_stack((previous[valid], weekly[valid]))
        # Minimize squared pointwise power error, with fixed ridge regularization.
        xx = daily.xx[valid].to_numpy()
        target = (daily.xy[valid] - baseline * daily.xx[valid]).to_numpy()
        weights = np.linalg.solve(
            features.T @ (xx[:, None] * features) + np.eye(2),
            features.T @ target,
        )
        models[site] = (baseline, weights)
    return models


def predict(models, history, forecast):
    baseline, weights = models[forecast.site.iloc[0]]
    history = history.sort_values("time")
    x = history.nwp_ghi.to_numpy().reshape(7, 96) / 1000
    y = (history.power_mw / history.capacity_mw).to_numpy().reshape(7, 96)
    deviation = daily_gain(x, y, baseline) - baseline
    slope = baseline + weights @ [deviation[-1], deviation.mean()]
    fraction = np.clip(slope * forecast.nwp_ghi.to_numpy() / 1000, 0, 1)
    return fraction * forecast.capacity_mw.to_numpy()
