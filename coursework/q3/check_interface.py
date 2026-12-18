"""Exercise the unmodified file-mode driver using three held-out public examples."""
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

import solution
from run import load


def main():
    root = Path(__file__).resolve().parent
    data = load(root / "train.csv")
    cutoff = pd.Timestamp("2025-11-30")
    training = data[data.time < cutoff]
    model = solution.fit(training)
    before = pickle.dumps(model)
    histories, forecasts, expected = [], [], []
    for site, frame in data[data.time >= cutoff].groupby("site"):
        case = frame.sort_values("time").iloc[:768]
        history = case.iloc[:672].copy()
        forecast = case.iloc[672:][["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]]
        prediction = solution.predict(model, history, forecast)
        assert prediction.shape == (96,) and np.isfinite(prediction).all()
        assert np.all((prediction >= 0) & (prediction <= forecast.capacity_mw))
        expected.append(forecast[["time"]].assign(case_id=site, prediction_mw=prediction))
        histories.append(history.assign(case_id=site))
        forecasts.append(forecast.assign(case_id=site))
    assert before == pickle.dumps(model)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        training.to_csv(folder / "train.csv", index=False)
        pd.concat(histories[::-1]).to_csv(folder / "history.csv", index=False)
        pd.concat(forecasts[::-1]).to_csv(folder / "forecast.csv", index=False)
        subprocess.run([sys.executable, "-B", str(root / "run.py"), ".", "out.csv"],
                       cwd=folder, check=True)
        actual = pd.read_csv(folder / "out.csv", parse_dates=["time"])
        target = pd.concat(expected, ignore_index=True)
        pd.testing.assert_frame_equal(actual[["case_id", "time"]], target[["case_id", "time"]],
                                      check_dtype=False)
        np.testing.assert_allclose(actual.prediction_mw, target.prediction_mw, atol=1e-10)
    print("PASS: 3 sites, 288 finite ordered forecasts, immutable model, file-mode replay")


if __name__ == "__main__":
    main()
