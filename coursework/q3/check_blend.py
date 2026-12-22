"""Local interface check for the blend_naive comparison method (not the submitted solution)."""
import pickle

import numpy as np
import pandas as pd

import blend_naive
from run import load


def main():
    data = load("train.csv").sort_values(["site", "time"])
    cutoff = pd.Timestamp("2025-11-30")
    training = data[data.time < cutoff]
    model = blend_naive.fit(training)
    before = pickle.dumps(model)
    print("weight %.2f inner_nmae %.4f inner_blocks %d"
          % (model["weight"], model["inner_nmae"], model["blocks"]))
    for site, frame in data[data.time >= cutoff].groupby("site"):
        case = frame.iloc[:768]
        history = case.iloc[:672].copy()
        forecast = case.iloc[672:][["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]]
        prediction = blend_naive.predict(model, history, forecast)
        again = blend_naive.predict(model, history, forecast)
        assert prediction.shape == (96,) and np.isfinite(prediction).all()
        assert np.all((prediction >= 0) & (prediction <= forecast.capacity_mw.to_numpy()))
        assert np.array_equal(prediction, again)
    assert before == pickle.dumps(model)
    print("PASS: 3 sites, 288 finite bounded deterministic predictions, model unchanged")


if __name__ == "__main__":
    main()
