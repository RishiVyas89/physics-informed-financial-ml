(* ::Package:: *)
(* F2 preparation: independent Wolfram Language implementation of the conventional volatility models
   (B1 HV22, B2 EWMA94, B2b EWMA-ML, B3 ARCH(1), B4 GARCH(1,1)) on SYNTHETIC data only.

   Run from the repository root after python/finance/test_f2_synthetic.py:
     & "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F2_conventional_models.wl

   Inputs (synthetic):  results/tables/finance/f2_synthetic_series.csv, f2_python_synthetic.json (fold geometry
                        and Python's fitted parameters, used only for the like-for-like cross-check)
   Output (synthetic):  results/tables/finance/f2_mathematica_synthetic.json

   Conventions follow python/finance/f_protocol.json: estimation on 100 r over the M window, start value
   sigma2_0 = omega + (alpha + beta) backcast with the 0.94-weighted backcast of the first 75 squared returns,
   frozen-parameter filtering through every later session, forecast at origin t from r[p], p <= t only,
   RV5 = Sqrt[sum of the five conditional variance forecasts] / 100.
   Session positions are zero-based as in Python; Wolfram list index = position + 1. *)

root = Directory[];
tabDir = FileNameJoin[{root, "results", "tables", "finance"}];
checks = <||>;
check[name_, ok_, info_ : <||>] := (checks[name] = Join[<|"pass" -> TrueQ[ok]|>, info];
   Print[If[TrueQ[ok], "[PASS] ", "[FAIL] "], name, "  ", info]);

csv = Import[FileNameJoin[{tabDir, "f2_synthetic_series.csv"}], "CSV", "HeaderLines" -> 1];
r = N[csv[[All, 2]]];
nS = Length[r];
py = Import[FileNameJoin[{tabDir, "f2_python_synthetic.json"}], "RawJSON"];
plan = py["meta"]["fold_plan"];
matched = Join[Range[483, 2428], Range[2434, 2989]];       (* structural layout verified in F0 *)
scoring[k_] := Select[matched, plan[[k, "scoring_first_last", 1]] <= # <= plan[[k, "scoring_first_last", 2]] &];
unit = 100.;

(* ------------------------------------------------------------------ core *)
garchVar = Compile[{{x, _Real, 1}, {w, _Real}, {a, _Real}, {b, _Real}, {s0, _Real}},
   Module[{s = Table[0., {Length[x]}]}, s[[1]] = s0;
    Do[s[[t]] = w + a x[[t - 1]]^2 + b s[[t - 1]], {t, 2, Length[x]}]; s]];
backcast[x_] := With[{wt = 0.94^Range[0, Min[75, Length[x]] - 1]}, wt . (x[[;; Length[wt]]]^2)/Total[wt]];
nll[x_, s_] := 0.5 Total[Log[2. Pi] + Log[s] + x^2/s];
window[{a_, b_}] := unit r[[a + 1 ;; b + 1]];
recursion["B2_EWMA94", _] := {0., 0.06, 0.94};
recursion["B2b_EWMA_ML", p_] := {0., 1 - p["lambda"], p["lambda"]};
recursion["B3_ARCH1_N", p_] := {p["omega"], p["alpha"], 0.};
recursion["B4_GARCH11_N", p_] := {p["omega"], p["alpha"], p["beta"]};
start[{w_, a_, b_}, bc_] := w + (a + b) bc;                (* arch convention *)
loglik[x_, {w_, a_, b_}] := -nll[x, garchVar[x, w, a, b, start[{w, a, b}, backcast[x]]]];

fitModel["B2_EWMA94", x_] := <|"params" -> <|"lambda" -> 0.94|>, "loglik" -> loglik[x, {0., 0.06, 0.94}]|>;
fitModel["B2b_EWMA_ML", x_] := Module[{f, cand, best, ll},
   ll[l_?NumericQ] := loglik[x, {0., 1 - l, l}];
   f = FindMinimum[{-ll[l], 0.80 <= l <= 0.995}, {l, 0.94}, AccuracyGoal -> 12, PrecisionGoal -> 12];
   cand = {l /. Last[f], 0.80, 0.995};
   best = First[MinimalBy[cand, -loglik[x, {0., 1 - #, #}] &]];
   <|"params" -> <|"lambda" -> best|>, "loglik" -> loglik[x, {0., 1 - best, best}], "at_bound" -> best != cand[[1]]|>];
fitModel["B3_ARCH1_N", x_] := Module[{v = Mean[x^2], f, ll},
   ll[w_?NumericQ, a_?NumericQ] := loglik[x, {w, a, 0.}];
   f = FindMinimum[{-ll[w, a], w > 0 && 0 <= a < 1}, {{w, 0.5 v}, {a, 0.5}}, Method -> "InteriorPoint",
     AccuracyGoal -> 12, PrecisionGoal -> 12];
   <|"params" -> <|"omega" -> (w /. Last[f]), "alpha" -> (a /. Last[f])|>, "loglik" -> -First[f]|>];
fitModel["B4_GARCH11_N", x_] := Module[{v = Mean[x^2], f, ll},
   ll[w_?NumericQ, a_?NumericQ, b_?NumericQ] := loglik[x, {w, a, b}];
   f = FindMinimum[{-ll[w, a, b], w > 0 && a >= 0 && b >= 0 && a + b < 1},
     {{w, 0.05 v}, {a, 0.05}, {b, 0.90}}, Method -> "InteriorPoint", AccuracyGoal -> 12, PrecisionGoal -> 12];
   <|"params" -> <|"omega" -> (w /. Last[f]), "alpha" -> (a /. Last[f]), "beta" -> (b /. Last[f])|>,
    "loglik" -> -First[f]|>];

(* Frozen-parameter filtering from the window start through position `last`; one-step forecasts
   sigma2_{p+1|p} = w + a x_p^2 + b sigma2_p for p = first .. last (percent^2). *)
oneStep[{first_, end_}, rec_, rr_, last_] := Module[{x = unit rr[[first + 1 ;; last + 1]], s, bc},
   bc = backcast[unit rr[[first + 1 ;; end + 1]]];
   s = garchVar[x, rec[[1]], rec[[2]], rec[[3]], start[rec, bc]];
   rec[[1]] + rec[[2]] x^2 + rec[[3]] s];
path5[sNext_, {w_, a_, b_}] := NestList[w + (a + b) # &, sNext, 4];
forecastRV[model_, {first_, end_}, rec_, rr_, origins_] := If[model === "B1_HV22",
   Sqrt[5./22] Table[Sqrt[Total[rr[[t - 21 + 1 ;; t + 1]]^2]], {t, origins}],
   Module[{nx = oneStep[{first, end}, rec, rr, Max[origins]]},
    Table[Sqrt[Total[path5[nx[[t - first + 1]], rec]]]/unit, {t, origins}]]];

models = {"B1_HV22", "B2_EWMA94", "B2b_EWMA_ML", "B3_ARCH1_N", "B4_GARCH11_N"};

(* ------------------------------------------------------------------ fit and forecast every fold *)
results = <||>;
Do[Module[{win = plan[[k, "outer_estimation"]], x, fit, rec, pyFit, recPy, org, fOwn, fPy, llAtPy},
    x = window[win]; org = scoring[k];
    Do[
     If[m === "B1_HV22",
      fOwn = forecastRV[m, win, {}, r, org];
      results[StringJoin["fold", ToString[k], "_", m]] = <|"rv5_own" -> fOwn, "rv5_python_params" -> fOwn|>,
      fit = fitModel[m, x]; rec = recursion[m, fit["params"]];
      pyFit = py["fits"][StringJoin["fold", ToString[k], "_", m]]["params_percent_scale"];
      recPy = recursion[m, pyFit];
      llAtPy = loglik[x, recPy];
      fOwn = forecastRV[m, win, rec, r, org];
      fPy = forecastRV[m, win, recPy, r, org];
      results[StringJoin["fold", ToString[k], "_", m]] = Join[fit,
        <|"loglik_at_python_params" -> llAtPy, "rv5_own" -> fOwn, "rv5_python_params" -> fPy|>]],
     {m, models}]], {k, 4}];
Print["fits done"];

(* ------------------------------------------------------------------ checks (Mathematica side) *)
k4 = 4; win4 = plan[[k4, "outer_estimation"]]; org4 = scoring[k4];
g4 = results["fold4_B4_GARCH11_N"]["params"]; rec4 = recursion["B4_GARCH11_N", g4];

check["positive_variance_all_folds_models",
  And @@ Flatten[Table[With[{rec = If[m === "B2_EWMA94", {0., 0.06, 0.94},
        recursion[m, results[StringJoin["fold", ToString[k], "_", m]]["params"]]]},
      Min[oneStep[plan[[k, "outer_estimation"]], rec, r, nS - 1]] > 0], {k, 4}, {m, Rest[models]}]]];

(* multistep sum vs Monte Carlo with Mathematica's own generator *)
SeedRandom[20261211, Method -> "MersenneTwister"];
sNext = oneStep[win4, rec4, r, org4[[101]]][[org4[[101]] - win4[[1]] + 1]];
mc = Module[{s = ConstantArray[sNext, 400000], cum = ConstantArray[0., 400000], e2},
   Do[e2 = s RandomVariate[NormalDistribution[], 400000]^2; cum += e2;
    s = rec4[[1]] + rec4[[2]] e2 + rec4[[3]] s, {5}]; cum];
check["multistep_sum_vs_monte_carlo", Abs[Mean[mc] - Total[path5[sNext, rec4]]] < 4 StandardDeviation[mc]/Sqrt[400000],
  <|"analytic" -> Total[path5[sNext, rec4]], "mc" -> Mean[mc], "jensen_relative_gap" -> 1 - Mean[Sqrt[mc]]/Sqrt[Total[path5[sNext, rec4]]]|>];

unc = rec4[[1]]/(1 - rec4[[2]] - rec4[[3]]);
check["long_horizon_convergence", Abs[Last[NestList[rec4[[1]] + (rec4[[2]] + rec4[[3]]) # &, sNext, 5000]] - unc] < 10^-9 unc,
  <|"unconditional_percent2" -> unc|>];

(* shock on the origin day: impact a * delta(x^2), then decay (a + b) per step; EWMA flat *)
t0 = org4[[51]]; bumped = ReplacePart[r, t0 + 1 -> r[[t0 + 1]] + 0.03];
shock[rec_] := Module[{p0, p1},
   p0 = path5[oneStep[win4, rec, r, t0][[t0 - win4[[1]] + 1]], rec];
   p1 = path5[oneStep[win4, rec, bumped, t0][[t0 - win4[[1]] + 1]], rec]; p1 - p0];
dG = shock[rec4]; dE = shock[{0., 0.06, 0.94}];
check["shock_response", Abs[dG[[1]] - rec4[[2]] ((unit bumped[[t0 + 1]])^2 - (unit r[[t0 + 1]])^2)] < 10^-9 &&
   Max[Abs[Ratios[dG] - (rec4[[2]] + rec4[[3]])]] < 10^-8 && Max[Abs[Ratios[dE] - 1]] < 10^-12,
  <|"garch_decay" -> Ratios[dG], "half_life" -> Log[0.5]/Log[rec4[[2]] + rec4[[3]]]|>];

(* no look-ahead: forecasts at t unchanged when r after t is replaced; parameters unchanged when
   returns after the estimation window are replaced *)
tampered = Join[r[[;; org4[[100]] + 1]], 0.05 RandomVariate[NormalDistribution[], nS - org4[[100]] - 1]];
check["no_lookahead_forecast", And @@ Table[
    forecastRV[m, win4, If[m === "B1_HV22", {}, If[m === "B2_EWMA94", {0., 0.06, 0.94},
        recursion[m, results[StringJoin["fold4_", m]]["params"]]]], tampered, {org4[[100]]}] ===
     forecastRV[m, win4, If[m === "B1_HV22", {}, If[m === "B2_EWMA94", {0., 0.06, 0.94},
        recursion[m, results[StringJoin["fold4_", m]]["params"]]]], r, {org4[[100]]}], {m, models}]];
tamperedFit = Join[r[[;; win4[[2]] + 1]], 0.05 RandomVariate[NormalDistribution[], nS - win4[[2]] - 1]];
check["no_lookahead_parameters", fitModel["B4_GARCH11_N", unit tamperedFit[[win4[[1]] + 1 ;; win4[[2]] + 1]]]["params"] === g4];

(* units: the same recursion in decimal units with omega / 1e4 gives variance / 1e4 *)
xd = r[[win4[[1]] + 1 ;; org4[[-1]] + 1]];
sDec = garchVar[xd, rec4[[1]]/10^4, rec4[[2]], rec4[[3]], start[rec4, backcast[unit r[[win4[[1]] + 1 ;; win4[[2]] + 1]]]]/10^4];
nxDec = rec4[[1]]/10^4 + rec4[[2]] xd^2 + rec4[[3]] sDec;
check["percent_decimal_units", Max[Abs[nxDec/(oneStep[win4, rec4, r, org4[[-1]]]/10^4) - 1]] < 10^-12];

(* Mathematica's built-in GARCH estimator on the same window, for reference (its own start convention) *)
est = EstimatedProcess[window[win4], GARCHProcess[1, 1]];
builtin = {est[[1]], est[[2, 1]], est[[3, 1]]};
check["estimatedprocess_close_to_own_fit", Max[Abs[builtin - Values[g4]]/Values[g4]] < 0.15,
  <|"builtin" -> builtin, "own" -> Values[g4], "note" -> "different start-value convention; agreement only approximate"|>];

(* ------------------------------------------------------------------ export *)
meta = <|"mathematica_version" -> $Version, "data" -> "synthetic only", "seed" -> 20261211,
   "failures" -> Keys[Select[checks, ! #["pass"] &]]|>;
Export[FileNameJoin[{tabDir, "f2_mathematica_synthetic.json"}],
  <|"meta" -> meta, "checks" -> checks, "results" -> results|>, "RawJSON", "Compact" -> True];
Print[Count[Values[checks], _?(#["pass"] &)], "/", Length[checks], " checks passed"];
Exit[If[meta["failures"] === {}, 0, 1]];
