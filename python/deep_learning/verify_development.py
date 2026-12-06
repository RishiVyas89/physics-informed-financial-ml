"""Verify the authorized development input and references; emit aggregate metadata only."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_xgboost_physics import FEATURES, folds
from walk_forward_xgboost import DATA_FILE, OUT, TARGET, load_matched_data, load_ridge_reference, verify_alignment

EXPECTED = "7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29"


def main():
    digest = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise ValueError("Unapproved development snapshot")
    data = load_matched_data()
    ridge = load_ridge_reference()
    refs = {key: pd.read_csv(OUT / f"xgb_{key}_predictions.csv",parse_dates=["Date"],
                             float_precision="round_trip") for key in ("fixed","tuned")}
    summary, blocks = [], []
    for f, train, score, inner, val in folds(data):
        assert (len(inner),len(val),len(train),len(score)) == (1232+252*(f-1),252,1489+252*(f-1),252)
        gaps = [int(b.session_position.iloc[0]-a.session_position.iloc[-1]) for a,b in [(inner,val),(train,score)]]
        assert gaps == [6,6]
        blocks.append(score.assign(fold=f).rename(columns={TARGET:"actual"}))
        summary.append(dict(fold=f,inner_train=len(inner),inner_validation=len(val),outer_train=len(train),
                            outer_score=len(score),session_distances=gaps,score_start=str(score.Date.iloc[0].date()),
                            score_end=str(score.Date.iloc[-1].date())))
    pooled = pd.concat(blocks,ignore_index=True)
    for reference in [ridge,*refs.values()]:
        verify_alignment(pooled,reference)
        np.testing.assert_array_equal(pooled.actual,reference.actual)
    for filename in ("predictions.csv","fixed_predictions.csv"):
        archive = pd.read_csv(OUT/"physics"/filename,parse_dates=["Date"],float_precision="round_trip")
        assert set(archive.model)==set(FEATURES)
        for _,group in archive.groupby("model"):
            reference = group.sort_values("Date").reset_index(drop=True)
            verify_alignment(pooled,reference)
            np.testing.assert_array_equal(pooled.actual,reference.actual)
    assert pooled.Date.is_unique and pooled.Date.is_monotonic_increasing and len(pooled)==1008
    assert len(FEATURES["X10"])==24
    print(json.dumps(dict(sha256=digest,shape=[2990,28],candidate_predictors=24,matched=len(data),
        labels=data.split.value_counts().to_dict(),cutoff=str(data.Date.max().date()),target=TARGET,
        origins=len(pooled),folds=summary,missing_scoring_sessions=int(np.diff(pooled.session_position).sum()-1007),
        references=["Ridge conventional","X0 fixed","X1 tuned","X1-X10 tuned and fixed physics archives"] ),indent=2))


if __name__ == "__main__":
    main()
