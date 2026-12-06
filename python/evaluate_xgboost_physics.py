"""Development-only nonlinear feature ablations on the frozen nested splits."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from tune_xgboost import fit_xgboost, tune_model, SEARCH_GRID
from walk_forward_xgboost import (
    OUT, PARAMS, BASE_FEATURES, HURST, SIGNED_PE, ABSOLUTE_PE, DIFFUSION,
    ALL_FEATURES, TARGET, BLOCK_SIZE, GAP, N_SPLITS, POSITIVE_FLOOR,
    load_matched_data, load_ridge_reference, verify_alignment, forecast_scores,
)

ABS_H = [name for name in HURST if "_abs_" in name]
RAW = [name for name in DIFFUSION if "_raw_" in name]
FEATURES = {key: BASE_FEATURES + extra for key, extra in {
    "X1": [], "X2": HURST, "X3": ABS_H, "X4": SIGNED_PE + ABSOLUTE_PE,
    "X5": ABSOLUTE_PE, "X6": DIFFUSION, "X7": RAW, "X8": ABS_H + ABSOLUTE_PE,
    "X9": ABS_H + ABSOLUTE_PE + RAW,
}.items()}
FEATURES["X10"] = ALL_FEATURES
DEST = OUT / "physics"


def folds(data):
    split = TimeSeriesSplit(n_splits=N_SPLITS, test_size=BLOCK_SIZE, gap=GAP)
    for fold, (ti, si) in enumerate(split.split(data), 1):
        train, score = data.iloc[ti], data.iloc[si]
        inner, val = train.iloc[:-(BLOCK_SIZE + GAP)], train.iloc[-BLOCK_SIZE:]
        assert si[0] - ti[-1] == val.index[0] - inner.index[-1] == GAP + 1
        assert inner.Date.max() < val.Date.min() <= val.Date.max() < score.Date.min()
        yield fold, train, score, inner, val


def main():
    data = load_matched_data()
    ref = pd.read_csv(OUT / "xgb_tuned_predictions.csv", parse_dates=["Date"],
                      float_precision="round_trip")
    verify_alignment(ref, load_ridge_reference())
    baseline = json.loads((OUT / "xgb_tuned_parameters.json").read_text())
    assert baseline["search_grid"] == SEARCH_GRID and baseline["base_parameters"] == PARAMS
    assert baseline["features"] == FEATURES["X1"]
    DEST.mkdir(exist_ok=True)
    predictions = [ref.assign(model="X1")]
    scores, trials = [], []
    for fold, train, score, inner, val in folds(data):
        reference = ref.loc[ref.fold == fold].reset_index(drop=True)
        for name, cols in FEATURES.items():
            if name == "X1":
                frame = reference
                params = baseline["selected_parameters"][str(fold)]
            else:
                best, error, records = tune_model(inner, val, cols)
                trials.extend(dict(model=name, fold=fold, **r) for r in records)
                model = fit_xgboost(train, cols, best)
                model.save_model(DEST / f"{name}_fold{fold}.ubj")
                frame = pd.DataFrame(dict(Date=score.Date, fold=fold, model=name,
                    actual=score[TARGET], prediction=model.predict(score[cols]).astype(float))).reset_index(drop=True)
                verify_alignment(frame, reference)
                params = dict(**best, inner_rmse=error)
                predictions.append(frame)
            scores.append(dict(model=name, fold=fold, train_rows=len(train), inner_rows=len(inner),
                validation_rows=len(val), score_rows=len(score), **params, **forecast_scores(frame.actual, frame.prediction)))
            print(f"Completed {name} fold {fold}", flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    assert len(pred) == 10080 and not pred.duplicated(["model", "Date"]).any()
    assert len(trials) == 1728 and len(scores) - N_SPLITS == 36
    pooled = []
    for name in FEATURES:
        frame = pred[pred.model == name].sort_values("Date").reset_index(drop=True)
        verify_alignment(frame, ref)
        pooled.append(dict(model=name, **forecast_scores(frame.actual, frame.prediction)))
    summary = pd.DataFrame(pooled)
    summary["rmse_change_pct"] = 100 * (summary.rmse / summary.rmse.iloc[0] - 1)
    affected = pred[pred.prediction < POSITIVE_FLOOR]
    for filename, table in dict(predictions=pred, folds=pd.DataFrame(scores), trials=pd.DataFrame(trials),
                                pooled=summary, floored=affected).items():
        table.to_csv(DEST / f"{filename}.csv", index=False)
    (DEST / "features.json").write_text(json.dumps(FEATURES, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
