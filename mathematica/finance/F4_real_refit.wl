(* ::Package:: *)
(* F4 independent check on the development folds (docs/finance/F4_design.md revision 3, section 9):
   Mathematica's own Gaussian-likelihood refit of GX-H, GX-PE, GX-D and GX-RV on the training-only M window of every
   fold, with its own regressor alignment (section 3.2) and training-only standardisation, plus RV5 forecasts
   (frozen-feature policy) at the scoring origins.

   Run after python/finance/run_f4.py, from the repository root:
     & "C:\Program Files\Wolfram Research\WolframScript\wolframscript.exe" -file mathematica/finance/F4_real_refit.wl

   Inputs:  the approved snapshot (SHA-256 verified before parsing);
            results/tables/finance/private/f4_mathematica_input.json (windows, archived B4, Python estimates,
            and the physics value for session 2990, which the snapshot has no row for)
   Outputs: results/tables/finance/f4_mathematica_real.json             aggregate: parameters, log-likelihoods, moments
            results/tables/finance/private/f4_mathematica_forecasts.json per-origin forecasts (git-ignored) *)

root = Directory[];
snap = FileNameJoin[{root, "data", "processed", "ml_dataset_v1_all_physics_dev.csv"}];
sha = "7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29";
If[ToLowerCase[Hash[ReadByteArray[snap], "SHA256", "HexString"]] =!= sha, Print["checksum mismatch"]; Exit[1]];
tabDir = FileNameJoin[{root, "results", "tables", "finance"}];
privDir = FileNameJoin[{tabDir, "private"}];

raw = Import[snap, "CSV", "HeaderLines" -> 0];
header = First[raw]; body = Rest[raw];
col[name_] := body[[All, First@FirstPosition[header, name]]];
rr = col["r"];
If[Length[rr] =!= 2990 || ! AllTrue[Rest[rr], NumericQ], Print["unexpected return column"]; Exit[1]];
r = N@Prepend[Rest[rr], 0.];            (* index p + 1 <-> session position p *)
unit = 100.;

inp = Import[FileNameJoin[{privDir, "f4_mathematica_input.json"}], "RawJSON"];
featureOf = <|"GX-H" -> "hurst_abs_r_252", "GX-PE" -> "pe_abs_r_252_m3", "GX-D" -> "diff_centered_252", "GX-RV" -> "RV22_past"|>;
keyOf = <|"GX-H" -> "H", "GX-PE" -> "PE", "GX-D" -> "D"|>;

(* Aligned raw regressor for variance date t (section 3.2), t = 0 .. 2990, returned as a list indexed t + 1. *)
aligned[arm_, f_] := Module[{c = N@col[featureOf[arm]]},
   If[arm === "GX-RV",
    Prepend[Log[c], Indeterminate],                                   (* date t <- ln RV22_past row t - 1 *)
    Append[c, f["physics_date_2990"][keyOf[arm]]]]];                  (* date t <- stored row t; 2990 supplied *)

gxVar = Compile[{{x, _Real, 1}, {z, _Real, 1}, {w, _Real}, {a, _Real}, {b, _Real}, {d, _Real}, {s0, _Real}},
   Module[{s = Table[0., {Length[x]}]}, s[[1]] = s0;
    Do[s[[t]] = w Exp[d z[[t]]] + a x[[t - 1]]^2 + b s[[t - 1]], {t, 2, Length[x]}]; s]];
backcast[x_] := With[{wt = 0.94^Range[0, Min[75, Length[x]] - 1]}, wt . (x[[;; Length[wt]]]^2)/Total[wt]];
nll[x_, s_] := 0.5 Total[Log[2. Pi] + Log[s] + x^2/s];
loglik[x_, z_, {w_, a_, b_, d_}] := -nll[x, gxVar[x, z, w, a, b, d, w + (a + b) backcast[x]]];

agg = <||>; fcs = <||>;
Do[Module[{k = f["fold"], P0 = f["P0"], E = f["E"], last = f["last_origin"], org = f["scoring_positions"],
    x, xp, b4 = f["b4_archived"], v},
   x = unit r[[P0 + 1 ;; E + 1]]; xp = unit r[[P0 + 1 ;; last + 1]]; v = Mean[x^2];
   Do[Module[{A, trainVals, m, sd, z, zFit, ll, sol, th, py, next, fcAt},
      A = aligned[arm, f][[P0 + 1 ;; last + 2]];                       (* dates P0 .. last + 1 *)
      trainVals = A[[2 ;; E - P0 + 1]];                                (* dates P0 + 1 .. E *)
      m = Mean[trainVals]; sd = Sqrt[Mean[(trainVals - m)^2]];
      z = (A - m)/sd; z[[1]] = 0.;                                      (* date P0 is never used by the recursion *)
      zFit = z[[;; E - P0 + 1]];
      ll[w_?NumericQ, a_?NumericQ, b_?NumericQ, d_?NumericQ] := loglik[x, zFit, {w, a, b, d}];
      sol = FindMinimum[{-ll[w, a, b, d], 1.*^-8 v <= w <= 10 v && 0 <= a <= 1 && 0 <= b <= 1 && a + b <= 1 && -3 <= d <= 3},
        {{w, b4["omega"]}, {a, b4["alpha"]}, {b, b4["beta"]}, {d, 0.}}, Method -> "InteriorPoint",
        AccuracyGoal -> 12, PrecisionGoal -> 12];
      th = {w, a, b, d} /. Last[sol];
      py = f["python"][arm];
      fcAt[{w0_, a0_, b0_, d0_}] := Module[{s = gxVar[xp, z[[;; Length[xp]]], w0, a0, b0, d0, w0 + (a0 + b0) backcast[x]]},
        Table[Module[{i = t - P0 + 1, c},
          c = w0 Exp[d0 z[[i + 1]]];
          Sqrt[Total[NestList[c + (a0 + b0) # &, c + a0 xp[[i]]^2 + b0 s[[i]], 4]]]/unit], {t, org}]];
      agg[StringJoin["fold", ToString[k], "|", arm]] = <|"theta" -> th, "loglik" -> -First[sol],
        "loglik_at_python_theta" -> loglik[x, zFit, py["theta"]], "python_loglik" -> py["loglik"],
        "mean" -> m, "sd" -> sd, "python_mean" -> First[py["mean"]], "python_sd" -> First[py["sd"]]|>;
      fcs[StringJoin["fold", ToString[k], "|", arm, "|mathematica_params"]] = fcAt[th];
      fcs[StringJoin["fold", ToString[k], "|", arm, "|python_params"]] = fcAt[py["theta"]];
      Print["fold ", k, " ", arm, " delta ", th[[4]], "  dLL ", -First[sol] - py["loglik"]]],
    {arm, {"GX-H", "GX-PE", "GX-D", "GX-RV"}}]],
  {f, inp["folds"]}];

Export[FileNameJoin[{tabDir, "f4_mathematica_real.json"}],
  <|"meta" -> <|"mathematica_version" -> $Version, "snapshot_sha256" -> sha,
     "note" -> "parameters (percent scale), log-likelihoods and standardisation moments only; per-origin forecasts are private"|>,
    "fits" -> agg|>, "RawJSON", "Compact" -> False];
Export[FileNameJoin[{privDir, "f4_mathematica_forecasts.json"}], fcs, "RawJSON", "Compact" -> True];
Print["done"];
