(* ::Package:: *)
(* F2 independent check on the development folds (protocol v1.0, estimation.independent_checks):
   Mathematica's own Gaussian-likelihood refit of B4 (and B3, B2b) on the training-only M window of every fold,
   plus B4 on L, and the RV5 forecasts at the scoring origins (all F2 models).

   Run after python/finance/run_f2.py:
     & "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F2_real_refit.wl

   Inputs:  the approved snapshot (SHA-256 verified before parsing);
            results/tables/finance/private/f2_real_windows.json (window positions; Python's B4 estimates)
   Outputs: results/tables/finance/f2_mathematica_real.json            aggregate: parameters and log-likelihoods
            results/tables/finance/private/f2_mathematica_forecasts.json per-origin forecasts (git-ignored) *)

root = Directory[];
snap = FileNameJoin[{root, "data", "processed", "ml_dataset_v1_all_physics_dev.csv"}];
sha = "7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29";
If[ToLowerCase[Hash[ReadByteArray[snap], "SHA256", "HexString"]] =!= sha, Print["checksum mismatch"]; Exit[1]];
tabDir = FileNameJoin[{root, "results", "tables", "finance"}];
privDir = FileNameJoin[{tabDir, "private"}];

raw = Import[snap, "CSV", "HeaderLines" -> 0];
header = First[raw]; body = Rest[raw];
rr = body[[All, First@FirstPosition[header, "r"]]];
If[Length[rr] =!= 2990 || ! AllTrue[Rest[rr], NumericQ], Print["unexpected return column"]; Exit[1]];
r = N@Prepend[Rest[rr], 0.];        (* position 0 has no return; it is never used (windows start at 1 or 483) *)

Get[FileNameJoin[{root, "mathematica", "finance", "F2_core.wl"}]];
win = Import[FileNameJoin[{privDir, "f2_real_windows.json"}], "RawJSON"];

agg = <||>; fcs = <||>;
Do[Module[{k = f["fold"], wM = f["M"], wL = f["L"], org = f["scoring_positions"], key, res, rec, pyB4, recPy},
   pyB4 = win["python_B4_M"][ToString[k]];
   recPy = recursion["B4_GARCH11_N", pyB4];
   Do[
    key = StringJoin["M|fold", ToString[k], "|", m];
    Which[
     m === "B1_HV22", fcs[key] = forecastRV[m, wM, {}, r, org],
     m === "B2_EWMA94", fcs[key] = forecastRV[m, wM, {0., 0.06, 0.94}, r, org];
      agg[key] = <|"loglik" -> loglik[window[wM], {0., 0.06, 0.94}]|>,
     True,
      res = fitModel[m, window[wM]]; rec = recursion[m, res["params"]];
      fcs[key] = forecastRV[m, wM, rec, r, org];
      agg[key] = res],
    {m, models}];
   agg[StringJoin["M|fold", ToString[k], "|B4_GARCH11_N"]]["loglik_at_python_params"] = loglik[window[wM], recPy];
   fcs[StringJoin["M|fold", ToString[k], "|B4_GARCH11_N|python_params"]] = forecastRV["B4_GARCH11_N", wM, recPy, r, org];
   key = StringJoin["L|fold", ToString[k], "|B4_GARCH11_N"];
   res = fitModel["B4_GARCH11_N", window[wL]];
   agg[key] = res;
   fcs[key] = forecastRV["B4_GARCH11_N", wL, recursion["B4_GARCH11_N", res["params"]], r, org];
   Print["fold ", k, " B4 ", agg[StringJoin["M|fold", ToString[k], "|B4_GARCH11_N"]]["params"]]],
  {f, win["folds"]}];

Export[FileNameJoin[{tabDir, "f2_mathematica_real.json"}],
  <|"meta" -> <|"mathematica_version" -> $Version, "snapshot_sha256" -> sha,
     "note" -> "parameters (percent scale) and log-likelihoods only; per-origin forecasts are private"|>,
    "fits" -> agg|>, "RawJSON", "Compact" -> False];
Export[FileNameJoin[{privDir, "f2_mathematica_forecasts.json"}], fcs, "RawJSON", "Compact" -> True];
Print["done"];
