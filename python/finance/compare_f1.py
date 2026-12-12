"""Cross-check F1 point estimates: Mathematica (F1_stylized_facts.wl) vs Python (f1_stylized_facts.py).

    .venv-finance\\Scripts\\python.exe python/finance/compare_f1.py

Both inputs are aggregate JSON files; the comparison writes f1_crosscheck.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "results" / "tables" / "finance"


def main():
    py = json.loads((TAB / "f1_python.json").read_text(encoding="utf-8"))
    wl = json.loads((TAB / "f1_mathematica.json").read_text(encoding="utf-8"))
    D, W = py["distribution"]["D"], wl["D"]
    dep, lev = py["dependence"]["D"], py["leverage"]
    rows = []

    def cmp(name, a, b, tol, rel=False):
        a, b = np.asarray(a, float), np.asarray(b, float)
        gap = float(np.max(np.abs(a - b) / (np.abs(b) if rel else 1)))
        rows.append({"quantity": name, "max_gap": gap, "tolerance": tol, "relative": rel, "pass": gap <= tol})
        print(f"[{'PASS' if gap <= tol else 'FAIL'}] {name:<48} gap {gap:.2e} (tol {tol:g}{' rel' if rel else ''})")

    cmp("moments mean/sd/skew/exkurt", W["moments_mean_sd_skew_exkurt"],
        [D["mean"], D["sd"], D["skewness"], D["excess_kurtosis"]], 1e-10, rel=True)
    t = D["student_t_fit"]
    cmp("Student-t MLE (loc, scale, nu)", W["student_t_fit_mu_sigma_nu"], [t["loc"], t["scale"], t["nu"]], 2e-3, rel=True)
    cmp("Normal MLE (mu, sigma)", W["normal_fit_mu_sigma"], [D["normal_fit"]["mu"], D["normal_fit"]["sigma"]], 1e-12, rel=True)
    cmp("Hill alpha left/right (k = 2% n)", [W["hill_alpha_left"], W["hill_alpha_right"]],
        [D["hill_alpha_left_tail"], D["hill_alpha_right_tail"]], 1e-10, rel=True)
    cmp("ACF r, lags 1-100", W["acf_r"], dep["r"]["acf_1_to_100"], 1e-12)
    cmp("ACF |r|, lags 1-100", W["acf_abs_r"], dep["abs_r"]["acf_1_to_100"], 1e-12)
    cmp("ACF r^2, lags 1-100", W["acf_r2"], dep["r2"]["acf_1_to_100"], 1e-12)
    cmp("ARCH-robust s.e. of ACF r", W["robust_se_r"], dep["r"]["robust_se_1_to_100"], 1e-12)
    cmp("DFA H of |r| (project DFA grid)", W["dfa_H_abs_r"], py["memory"]["dfa_H_abs_r"], 1e-9)
    cmp("corr(r_t, r_{t+k}^2), k = 1-20", W["leverage_corr_r_t_r2_t+k"], lev["corr_r_t_r2_t+k"], 1e-12)
    cmp("corr(r_t, |r_{t+k}|), k = 1-20", W["leverage_corr_r_t_abs_t+k"], lev["corr_r_t_abs_t+k"], 1e-12)
    cmp("corr(r_t^2, r_{t+k}), k = 1-20", W["reverse_corr_r2_t_r_t+k"], lev["corr_r2_t_r_t+k_reverse"], 1e-12)
    cmp("news-impact decile means (next RV5^2)", W["news_decile_mean_next_rv5_sq"],
        lev["news_impact_deciles"]["mean_next_rv5_sq"], 1e-10, rel=True)
    cmp("news-impact decile means (next r^2)", W["news_decile_mean_next_r2"],
        lev["news_impact_deciles"]["mean_next_r2"], 1e-10, rel=True)
    cmp("large-move RV5^2 ratio neg/pos", W["large_move_ratio_rv5sq_after_neg_over_pos"],
        lev["large_move_ratio_rv5sq_after_neg_over_pos"], 1e-10, rel=True)
    P, PW = py["physics"], wl["physics"]
    cmp("RV22 tercile edges", PW["rv22_tercile_edges"], P["rv22_tercile_edges_full_dev"], 1e-12, rel=True)
    feats = list(P["features"])
    cmp("feature means (16)", [PW["features"][f]["mean"] for f in feats], [P["features"][f]["mean"] for f in feats], 1e-12, rel=True)
    # Permutation-entropy features take few distinct values (hundreds of ties). Mathematica's
    # SpearmanRho and scipy's average-rank Pearson treat ties differently (gaps ~1e-5); the
    # untied features must agree to rounding.
    sp = "spearman_with_rv22_past_and_rv5_target"
    untied = [f for f in feats if not f.startswith("pe_")]
    tied = [f for f in feats if f.startswith("pe_")]
    cmp("Spearman, untied features (8 x 2)", [PW["features"][f][sp] for f in untied],
        [P["features"][f][sp] for f in untied], 1e-10)
    cmp("Spearman, tied PE features (8 x 2; tie convention)", [PW["features"][f][sp] for f in tied],
        [P["features"][f][sp] for f in tied], 1e-4)
    cmp("feature means by RV22 tercile (16 x 3)",
        [PW["features"][f]["tercile_means_low_mid_high"] for f in feats],
        [P["features"][f]["tercile_means_low_mid_high"] for f in feats], 1e-12, rel=True)
    for k in range(1, 5):
        pk, wk = py["distribution"][f"T{k}"], wl["training_only"][f"T{k}"]
        cmp(f"training-only T{k}: moments", wk["moments"],
            [pk["mean"], pk["sd"], pk["skewness"], pk["excess_kurtosis"]], 1e-10, rel=True)
        td = py["training_only_dependence"][f"T{k}"]
        cmp(f"training-only T{k}: corr(r_t, r_t+1^2), DFA H|r|",
            [wk["corr_r_t_r2_t+1"], wk["dfa_H_abs_r"]], [td["corr_r_t_r2_t+1"], td["dfa_H_abs_r"]], 1e-9)
    ok = all(r["pass"] for r in rows)
    (TAB / "f1_crosscheck.json").write_text(json.dumps({"pass": ok, "mathematica_version": wl["meta"]["mathematica_version"],
                                                        "comparisons": rows}, indent=1), encoding="utf-8")
    print(f"\n{sum(r['pass'] for r in rows)}/{len(rows)} agree")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
