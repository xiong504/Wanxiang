"""Summarize validation_cases.csv, including the blend_naive comparison table."""
from math import comb

import numpy as np
import pandas as pd

SEED = 20261219
BOOTSTRAP = 20000


def summarize(cases):
    rows = []

    def add(scope, key, group, weight=""):
        delta = group.blend_naive - group.weather_only
        rows.append({
            "scope": scope,
            "key": key,
            "weight": weight,
            "SeasonalNaive": round(group.SeasonalNaive.mean(), 4),
            "weather_only": round(group.weather_only.mean(), 4),
            "with_history": round(group.with_history.mean(), 4),
            "blend_naive": round(group.blend_naive.mean(), 4),
            "delta_vs_weather_only": round(delta.mean(), 4),
            "improved": int((delta < 0).sum()),
            "total": len(group),
        })

    for window, group in cases.groupby("window_start"):
        add("window", window, group, f"{group.blend_weight.iloc[0]:.2f}")
    for site, group in cases.groupby("site"):
        add("site_all", site, group)
    official = cases[cases.window_start == "2025-11-30"]
    for site, group in official.groupby("site"):
        add("site_default", site, group, f"{group.blend_weight.iloc[0]:.2f}")
    for change, group in official.groupby("forecast_change"):
        add("change_default", change, group, f"{group.blend_weight.iloc[0]:.2f}")
    for change, group in cases.groupby("forecast_change"):
        add("change_all", change, group)
    add("overall", "all", cases)
    return pd.DataFrame(rows)


def interval(delta):
    rng = np.random.default_rng(SEED)
    draws = np.array([rng.choice(delta, size=len(delta), replace=True).mean()
                      for _ in range(BOOTSTRAP)])
    return np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def sign_p(delta):
    n = len(delta)
    k = int((delta < 0).sum())
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n


if __name__ == "__main__":
    cases = pd.read_csv("validation_cases.csv")
    table = summarize(cases)
    table.to_csv("blend_naive_summary.csv", index=False, float_format="%.4f")
    print(table.to_string(index=False))
    for name, group in [("default", cases[cases.window_start == "2025-11-30"]),
                        ("all", cases)]:
        delta = (group.blend_naive - group.weather_only).to_numpy()
        low, high = interval(delta)
        t = delta.mean() / (delta.std(ddof=1) / np.sqrt(len(delta)))
        print("%s: delta %.4f, sd %.4f, t %.3f, bootstrap 95%% CI [%.4f, %.4f], "
              "sign-test one-sided p %.3f, improved %d/%d"
              % (name, delta.mean(), delta.std(ddof=1), t, low, high,
                 sign_p(delta), int((delta < 0).sum()), len(delta)))
