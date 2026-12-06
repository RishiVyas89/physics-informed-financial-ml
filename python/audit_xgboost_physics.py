"""Audit saved nonlinear ablation outputs independently of model fitting."""
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from tune_xgboost import CANDIDATES, SEARCH_GRID
from evaluate_xgboost_physics import (
    DEST, OUT, FEATURES, TARGET, POSITIVE_FLOOR, folds, load_matched_data, forecast_scores,
)


def main():
    data = load_matched_data()
    read = lambda name: pd.read_csv(DEST / (name + ".csv"), float_precision="round_trip")
    predictions, scores, trials = (read(name) for name in ["predictions", "folds", "trials"])
    pooled = read("pooled").set_index("model")
    assert len(predictions) == 10080 and len(trials) == 1728
    assert len(scores) == 40 and len(list(DEST.glob("X*_fold*.ubj"))) == 36
    assert json.loads((DEST / "features.json").read_text()) == FEATURES
    ref = pd.read_csv(OUT / "xgb_tuned_predictions.csv", float_precision="round_trip")
    keys = ["Date", "fold", "actual", "prediction"]
    pd.testing.assert_frame_equal(ref[keys], predictions[predictions.model == "X1"][keys].reset_index(drop=True))
    for fold, train, score, inner, val in folds(data):
        for name, cols in FEATURES.items():
            frame = predictions[(predictions.model == name) & (predictions.fold == fold)]
            np.testing.assert_array_equal(frame.Date, score.Date.dt.strftime("%Y-%m-%d"))
            np.testing.assert_array_equal(frame.actual, score[TARGET])
            entry = scores[(scores.fold == fold) & (scores.model == name)].squeeze()
            assert [entry.train_rows, entry.inner_rows, entry.validation_rows, entry.score_rows] == [
                len(train), len(inner), len(val), len(score)]
            if name != "X1":
                candidates = trials[(trials.fold == fold) & (trials.model == name)].sort_values("trial")
                assert candidates[list(SEARCH_GRID)].to_dict("records") == CANDIDATES
                winner = candidates.sort_values(["inner_rmse", "max_depth", "n_estimators", "trial"]).iloc[0]
                assert all(entry[key] == winner[key] for key in [*SEARCH_GRID, "inner_rmse"])
                model = xgb.Booster(params={"nthread": 2})
                model.load_model(DEST / f"{name}_fold{fold}.ubj")
                assert model.feature_names == cols
                np.testing.assert_array_equal(frame.prediction, model.predict(xgb.DMatrix(score[cols], nthread=2)))
    for name, frame in predictions.groupby("model"):
        stats = forecast_scores(frame.actual, frame.prediction)
        for metric, value in stats.items():
            np.testing.assert_allclose(pooled.loc[name, metric], value, rtol=1e-13)
    affected = predictions[predictions.prediction < POSITIVE_FLOOR]
    assert len(affected) == len(read("floored")) == pooled.qlike_floor_count.sum()
    print("Passed forecast replay, exact target/date, winner, metric and count checks.")


if __name__ == "__main__":
    main()
