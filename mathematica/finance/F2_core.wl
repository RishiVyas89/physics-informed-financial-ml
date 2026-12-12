(* ::Package:: *)
(* Shared F2 model code (Wolfram Language): variance recursion, arch-style backcast, Gaussian likelihood,
   estimation of B2b/B3/B4, frozen-parameter filtering, analytic multi-step paths, RV5 mapping and HV22.
   Loaded by F2_conventional_models.wl (synthetic) and F2_real_refit.wl (development folds).
   Callers must define the global return vector r (decimal) before calling window[]. *)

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
