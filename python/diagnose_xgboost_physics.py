"""Fixed-parameter control, fold-specific diagnostics and native TreeSHAP."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import xgboost as xgb
from evaluate_xgboost_physics import (
    OUT, DEST, FEATURES, TARGET, POSITIVE_FLOOR, folds, fit_xgboost, forecast_scores,
    load_matched_data, verify_alignment,
)


def export_plot(fig, name):
    for axis in fig.axes:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
    fig.tight_layout()
    fig.savefig(DEST / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(DEST / (name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    data = load_matched_data()
    tuned = pd.read_csv(DEST / "predictions.csv", parse_dates=["Date"], float_precision="round_trip")
    selected = pd.read_csv(DEST / "folds.csv")
    baseline = pd.read_csv(OUT / "xgb_fixed_predictions.csv", parse_dates=["Date"], float_precision="round_trip")
    origins = pd.concat([s.assign(fold=f) for f, _, s, _, _ in folds(data)], ignore_index=True)
    origins = origins.rename(columns={TARGET: "actual"})
    verify_alignment(baseline, origins)
    if set(tuned.model) != set(FEATURES):
        raise ValueError("Unexpected tuned forecast configuration")
    for _, frame in tuned.groupby("model"):
        verify_alignment(frame.reset_index(drop=True), origins)
    fixed, strata, tails, attrs, interactions = [], [], [], [], []
    for fold, train, score, _, _ in folds(data):
        ref = baseline[baseline.fold == fold].reset_index(drop=True)
        origins = score.rename(columns={TARGET: "actual"}).assign(fold=fold).reset_index(drop=True)
        verify_alignment(ref, origins)
        low, high = train.RV22_past.quantile([1/3, 2/3])
        extreme = train[TARGET].quantile(.95)
        masks = {"low": score.RV22_past <= low, "medium": score.RV22_past.between(low, high, inclusive="right"),
                 "high": score.RV22_past > high, "extreme realized": score[TARGET] >= extreme}
        for name, cols in FEATURES.items():
            pred = tuned[(tuned.fold == fold) & (tuned.model == name)].reset_index(drop=True)
            verify_alignment(pred, ref)
            if name == "X1":
                fixed.append(ref.assign(model=name))
                row = selected[(selected.fold == fold) & (selected.model == name)].iloc[0]
                params = {k: int(row[k]) for k in ["max_depth", "n_estimators", "min_child_weight"]}
                params.update({k: float(row[k]) for k in ["learning_rate", "reg_lambda"]})
                booster = fit_xgboost(train, cols, params).get_booster()
            else:
                model = fit_xgboost(train, cols, {})
                fixed.append(pred.assign(prediction=model.predict(score[cols]).astype(float)))
                booster = xgb.Booster(params={"nthread": 2})
                booster.load_model(DEST / f"{name}_fold{fold}.ubj")
            matrix = xgb.DMatrix(score[cols], nthread=2)
            shap = booster.predict(matrix, pred_contribs=True)
            pair = booster.predict(matrix, pred_interactions=True)
            np.testing.assert_allclose(booster.predict(matrix), pred.prediction, atol=1e-8, rtol=0)
            np.testing.assert_allclose(shap.sum(axis=1), pred.prediction, atol=1e-6, rtol=0)
            np.testing.assert_allclose(pair.sum(axis=2), shap, atol=1e-6, rtol=0)
            np.testing.assert_allclose(pair, pair.swapaxes(1, 2), atol=1e-6, rtol=0)
            for i, feature in enumerate(cols):
                attrs.append(pd.DataFrame(dict(model=name, fold=fold, Date=pred.Date, feature=feature,
                    value=score[feature].to_numpy(), contribution=shap[:, i], bias=shap[:, -1])))
                for j in range(i):
                    interactions.append(dict(model=name, fold=fold, first=feature, second=cols[j],
                        mean_abs_interaction=np.abs(pair[:, i, j]).mean()))
            for regime, mask in masks.items():
                strata.append(pred[mask.to_numpy()].assign(regime=regime, low_cut=low, high_cut=high, extreme_cut=extreme))
    fixed = pd.concat(fixed)
    fixed.to_csv(DEST / "fixed_predictions.csv", index=False)
    fixed[fixed.prediction < POSITIVE_FLOOR].to_csv(DEST / "fixed_floored.csv", index=False)
    fixed_scores = []
    for name, frame in fixed.groupby("model", sort=False):
        verify_alignment(frame.reset_index(drop=True), baseline)
        fixed_scores.append(dict(model=name, **forecast_scores(frame.actual, frame.prediction)))
    pd.DataFrame(fixed_scores).to_csv(DEST / "fixed_scores.csv", index=False)
    regions = pd.concat(strata)
    regions.to_csv(DEST / "regime_observations.csv", index=False)
    summaries = [dict(model=model, regime=regime, n=len(group), **forecast_scores(group.actual, group.prediction))
                 for (model, regime), group in regions.groupby(["model", "regime"])]
    pd.DataFrame(summaries).to_csv(DEST / "regimes.csv", index=False)
    for name, group in tuned.groupby("model"):
        err = group.actual - group.prediction
        tails.append(dict(model=name, absolute_p95=abs(err).quantile(.95), absolute_p99=abs(err).quantile(.99),
                          worst_absolute=abs(err).max(), underprediction_p99=err.quantile(.99),
                          worst_date=group.loc[abs(err).idxmax(), "Date"]))
    pd.DataFrame(tails).to_csv(DEST / "tails.csv", index=False)
    attr = pd.concat(attrs)
    attr.to_csv(DEST / "shap_dependence.csv.gz", index=False)
    imp = attr.assign(magnitude=attr.contribution.abs()).groupby(["model", "feature"]).magnitude.mean().reset_index()
    imp.to_csv(DEST / "shap_importance.csv", index=False)
    inter = pd.DataFrame(interactions)
    inter.to_csv(DEST / "shap_interactions.csv", index=False)
    pair_means = inter.groupby(["model", "first", "second"], as_index=False).mean_abs_interaction.mean()
    pair_means.to_csv(DEST / "shap_interactions_pooled.csv", index=False)
    top_pairs = pair_means[pair_means.model == "X10"].nlargest(10, "mean_abs_interaction").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(top_pairs["first"] + " × " + top_pairs.second, top_pairs.mean_abs_interaction, color="#396a83")
    ax.set_xlabel("Mean absolute TreeSHAP interaction (one matrix entry)")
    export_plot(fig, "x10_interactions")
    top = imp[imp.model == "X10"].nlargest(10, "magnitude")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    axes[0].barh(top.feature[::-1], top.magnitude[::-1], color="#396a83")
    axes[0].set_xlabel("Mean absolute SHAP contribution")
    physics = imp[(imp.model == "X10") & ~imp.feature.isin(FEATURES["X1"])].nlargest(1, "magnitude").iloc[0].feature
    points = attr[(attr.model == "X10") & (attr.feature == physics)]
    axes[1].scatter(points.value, points.contribution, s=8, color="#397e80", alpha=.4, linewidths=0)
    axes[1].set(xlabel=physics, ylabel="SHAP contribution to volatility")
    export_plot(fig, "x10_attributions")
    matched = pd.read_csv(DEST / "matched_scores.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.5), sharey=True)
    for ax, metric in zip(axes, ["rmse", "mae", "qlike"]):
        for prefix, label, marker in [("X", "Tuned XGBoost", "o"), ("R", "Ridge", "x")]:
            g = matched[matched.model.str.startswith(prefix)]
            ax.scatter(g[metric], np.arange(len(g)), label=label, marker=marker)
        ax.set_xlabel(metric.upper())
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(np.arange(10), [k for k in FEATURES])
    axes[0].invert_yaxis()
    axes[-1].legend(fontsize=8)
    export_plot(fig, "matched_performance")


if __name__ == "__main__":
    main()
