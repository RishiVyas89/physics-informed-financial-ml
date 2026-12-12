(* ::Package:: *)
(* F1 stylized facts: independent Wolfram Language point estimates and the main figures.

   Descriptive only (no forecasting, no scoring). Reads the approved development snapshot
   after verifying its SHA-256, and reads results/tables/finance/f1_python.json for the
   dependence-aware intervals and synthetic contrasts (run python/finance/f1_stylized_facts.py
   first). Every point estimate shown in a figure is recomputed here.

   Run from the repository root (Mathematica 13.0.1 kernel):
     & "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F1_stylized_facts.wl

   Outputs (aggregate only, no dates, no per-observation tables):
     results/tables/finance/f1_mathematica.json
     results/figures/finance/f1_*.pdf and f1_*.png
*)

root = Directory[];
snap = FileNameJoin[{root, "data", "processed", "ml_dataset_v1_all_physics_dev.csv"}];
sha = "7b85f7ac24a333393d057126812f762367fee0498caebb9e3f3330117ec37c29";
If[ToLowerCase[Hash[ReadByteArray[snap], "SHA256", "HexString"]] =!= sha,
  Print["checksum mismatch"]; Exit[1]];
figDir = FileNameJoin[{root, "results", "figures", "finance"}];
tabDir = FileNameJoin[{root, "results", "tables", "finance"}];
If[!DirectoryQ[figDir], CreateDirectory[figDir, CreateIntermediateDirectories -> True]];
py = Import[FileNameJoin[{tabDir, "f1_python.json"}], "RawJSON"];

raw = Import[snap, "CSV", "HeaderLines" -> 0];
header = First[raw]; body = Rest[raw];
col[name_] := body[[All, First@FirstPosition[header, name]]];
r = N@col["r"]; close = N@col["Close"]; rv5t = N@col["RV5_target"]; rv22 = col["RV22_past"];
split = col["split"];
n = Length[r];
If[n =!= 2990, Print["unexpected length"]; Exit[1]];

physics = {"hurst_r_252", "hurst_r_504", "hurst_abs_r_252", "hurst_abs_r_504",
   "pe_r_252_m3", "pe_r_252_m4", "pe_r_504_m3", "pe_r_504_m4",
   "pe_abs_r_252_m3", "pe_abs_r_252_m4", "pe_abs_r_504_m3", "pe_abs_r_504_m4",
   "diff_raw_252", "diff_raw_504", "diff_centered_252", "diff_centered_504"};
conventional = {"r", "r_lag1", "r_lag2", "abs_r", "RV5_past", "RV22_past", "sigma20", "M10", "RV5_target"};
matchedQ = MapThread[MemberQ[{"train", "val"}, #1] && AllTrue[#2, NumericQ] &,
   {split, Transpose[col /@ Join[physics, conventional]]}];
matched = Flatten@Position[matchedQ, True];
If[Length[matched] =!= 2502 || First[matched] =!= 484, Print["matched sample mismatch"]; Exit[1]];

trainEnd = <|1 -> 1976, 2 -> 2228, 3 -> 2485, 4 -> 2737|>;  (* zero-based session positions *)
p0 = 483;
seg[k_] := r[[p0 + 1 ;; trainEnd[k] + 1]];

(* ------------------------------------------------------------- statistics *)
unbiasedMoments[x_] := Module[{m = Length[x], mu = Mean[x], c, g1, g2},
   c = x - mu;
   g1 = Mean[c^3]/Mean[c^2]^(3/2); g2 = Mean[c^4]/Mean[c^2]^2 - 3;
   {mu, StandardDeviation[x], Sqrt[m (m - 1)]/(m - 2) g1, (m - 1)/((m - 2) (m - 3)) ((m + 1) g2 + 6)}];
acf[x_, maxLag_ : 100] := Module[{c = x - Mean[x], g0},
   g0 = c . c; Table[c[[k + 1 ;;]] . c[[;; -k - 1]]/g0, {k, maxLag}]];
robustSE[x_, maxLag_ : 100] := Module[{c = x - Mean[x], g0},
   g0 = c . c; Table[Sqrt[Total[c[[k + 1 ;;]]^2 c[[;; -k - 1]]^2]]/g0, {k, maxLag}]];
hillAlpha[x_, k_] := Module[{s = Reverse@Sort@Select[x, # > 0 &]},
   1/(Mean[Log[s[[;; k]]]] - Log[s[[k + 1]]])];
(* DFA with the same window grid as python/hurst_dfa.py: floor(logspace(log10 10, log10 N/4, 20)), unique *)
dfaFit[x_] := Module[{m = Length[x], prof, sizes, fl},
   prof = Accumulate[x - Mean[x]];
   sizes = DeleteDuplicates@Floor[10^Subdivide[Log10[10.], Log10[N@Quotient[m, 4]], 19]];
   fl = Table[Module[{segs = Partition[prof[[;; Quotient[m, s] s]], s], t = Range[s] - (s + 1)/2.},
       Sqrt[Mean[Flatten[Map[(# - Mean[#] - ((t . (# - Mean[#]))/(t . t)) t) &, segs]]^2]]], {s, sizes}];
   {LeastSquares[Transpose[{ConstantArray[1., Length[sizes]], Log[N@sizes]}], Log[fl]][[2]], sizes, fl}];
lagCorr[x_, k_, f_ : (#^2 &)] := Correlation[x[[;; -k - 1]], f[x[[k + 1 ;;]]]];

mom = unbiasedMoments[r];
tFit = FindDistributionParameters[r, StudentTDistribution[\[Mu], \[Sigma], \[Nu]],
   ParameterEstimator -> "MaximumLikelihood"];
nFit = {Mean[r], Sqrt[Mean[(r - Mean[r])^2]]};
tDist = StudentTDistribution[\[Mu], \[Sigma], \[Nu]] /. tFit;
nDist = NormalDistribution @@ nFit;
k2 = Max[10, Round[0.02 n]];
acfR = acf[r]; acfA = acf[Abs[r]]; acfS = acf[r^2]; seR = robustSE[r];
{hAbs, dfaSizes, dfaFl} = dfaFit[Abs[r]];
lev = Table[lagCorr[r, k], {k, 20}];
levAbs = Table[lagCorr[r, k, Abs], {k, 20}];
rev = Table[Correlation[r[[k + 1 ;;]], r[[;; -k - 1]]^2], {k, 20}];

(* news impact by decile of r_t, positions 0..2984 *)
xv = r[[;; n - 5]]; nextR2 = r[[2 ;; n - 4]]^2; rvNext = rv5t[[;; n - 5]]^2;
edges = Quantile[xv, Range[0, 10]/10, {{1, -1}, {0, 1}}];
bin = Clip[(Count[edges, e_ /; e <= #] - 1) & /@ xv, {0, 9}];
decMeanRV = Table[Mean@Pick[rvNext, bin, i], {i, 0, 9}];
decMeanR2 = Table[Mean@Pick[nextR2, bin, i], {i, 0, 9}];
decMeanR = Table[Mean@Pick[xv, bin, i], {i, 0, 9}];
big = Map[# > Median[Abs[xv]] &, Abs[xv]];
ratioNegPos = Mean[Pick[rvNext, MapThread[#1 && #2 < 0 &, {big, xv}]]]/
   Mean[Pick[rvNext, MapThread[#1 && #2 > 0 &, {big, xv}]]];

(* physics features on matched rows *)
mrows = matched;
rv22m = N@rv22[[mrows]]; rv5m = rv5t[[mrows]];
tEdges = Quantile[rv22m, {1/3, 2/3}, {{1, -1}, {0, 1}}];
terc = Which[# <= tEdges[[1]], 0, # <= tEdges[[2]], 1, True, 2] & /@ rv22m;
phys = AssociationMap[Function[f, Module[{v = N@col[f][[mrows]]},
      <|"mean" -> Mean[v], "spearman_with_rv22_past_and_rv5_target" -> {SpearmanRho[v, rv22m], SpearmanRho[v, rv5m]},
        "tercile_means_low_mid_high" -> Table[Mean@Pick[v, terc, i], {i, 0, 2}]|>]], physics];

training = AssociationMap[Function[k, Module[{x = seg[k]},
      <|"n" -> Length[x], "moments" -> unbiasedMoments[x], "corr_r_t_r2_t+1" -> lagCorr[x, 1],
        "dfa_H_abs_r" -> First@dfaFit[Abs[x]]|>]], Keys[trainEnd]];

wl = <|"meta" -> <|"mathematica_version" -> $Version, "snapshot_sha256" -> sha,
     "content" -> "aggregate statistics only; no dates or per-observation values"|>,
   "D" -> <|"n" -> n, "moments_mean_sd_skew_exkurt" -> mom,
     "student_t_fit_mu_sigma_nu" -> ({\[Mu], \[Sigma], \[Nu]} /. tFit),
     "normal_fit_mu_sigma" -> nFit,
     "hill_k" -> k2, "hill_alpha_left" -> hillAlpha[-r, k2], "hill_alpha_right" -> hillAlpha[r, k2],
     "acf_r" -> acfR, "acf_abs_r" -> acfA, "acf_r2" -> acfS, "robust_se_r" -> seR,
     "dfa_H_abs_r" -> hAbs, "leverage_corr_r_t_r2_t+k" -> lev, "leverage_corr_r_t_abs_t+k" -> levAbs,
     "reverse_corr_r2_t_r_t+k" -> rev,
     "news_decile_mean_next_rv5_sq" -> decMeanRV, "news_decile_mean_next_r2" -> decMeanR2,
     "large_move_ratio_rv5sq_after_neg_over_pos" -> ratioNegPos|>,
   "physics" -> <|"rv22_tercile_edges" -> tEdges, "features" -> phys|>,
   "training_only" -> KeyMap[("T" <> ToString[#]) &, training]|>;
Export[FileNameJoin[{tabDir, "f1_mathematica.json"}], wl, "RawJSON", "Compact" -> False];
Print["moments ", mom, " t-fit ", {\[Mu], \[Sigma], \[Nu]} /. tFit, " H|r| ", hAbs];

(* ------------------------------------------------------------------ figures *)
c1 = RGBColor["#1b6ca8"]; c2 = RGBColor["#d1495b"]; c3 = RGBColor["#2a9d8f"]; grey = GrayLevel[0.55];
base = {Frame -> True, FrameStyle -> Directive[Black, 11], LabelStyle -> Directive[Black, 11],
   ImageSize -> 420, GridLines -> None, Axes -> False, ImagePadding -> {{60, 15}, {50, 15}}};
save[name_, g_] := (Export[FileNameJoin[{figDir, name <> ".pdf"}], g];
   Export[FileNameJoin[{figDir, name <> ".png"}], g, ImageResolution -> 200]; Print["figure ", name]);
legend[items_] := LineLegend[items[[All, 1]], items[[All, 2]], LegendMarkerSize -> 18];

(* F1-1 distribution *)
hist = Histogram[r, {0.001}, "PDF", ChartStyle -> Directive[GrayLevel[0.8], EdgeForm[GrayLevel[0.6]]]];
dens = Plot[{PDF[nDist, x], PDF[tDist, x]}, {x, -0.06, 0.06}, PlotStyle -> {{c1, Thick}, {c2, Thick, Dashed}},
   PlotRange -> All];
hl = HistogramList[r, {0.0025}, "PDF"];
mids = MovingAverage[hl[[1]], 2];
logPts = Select[Transpose[{mids, hl[[2]]}], #[[2]] > 0 &];
logPanel = Show[ListPlot[logPts, PlotStyle -> Directive[Black, PointSize[0.012]], ScalingFunctions -> {None, "Log"}],
   Plot[{PDF[nDist, x], PDF[tDist, x]}, {x, Min[r], Max[r]}, PlotStyle -> {{c1, Thick}, {c2, Thick, Dashed}},
     ScalingFunctions -> {None, "Log"}, PlotRange -> All],
   PlotRange -> {{Min[r] - 0.005, Max[r] + 0.005}, Log[{0.01, 100}]},  (* Show uses transformed coordinates *)
   FrameLabel -> {"daily log return", "density (log scale)"}, Sequence @@ base];
f1 = Legended[GraphicsRow[{Show[hist, dens, PlotRange -> {{-0.05, 0.05}, All}, Frame -> True,
      FrameLabel -> {"daily log return", "density"}, Sequence @@ base], logPanel}, ImageSize -> 880],
   legend[{{Directive[c1, Thick], "Normal (ML)"}, {Directive[c2, Thick, Dashed],
       "Student-t (ML), \[Nu] = " <> ToString[NumberForm[\[Nu] /. tFit, {3, 2}]]}}]];
save["f1_1_return_distribution", f1];

(* F1-2 QQ *)
qq = GraphicsRow[{QuantilePlot[r, nDist, PlotStyle -> Directive[c1, PointSize[0.008]],
      FrameLabel -> {"Normal quantiles", "empirical quantiles"}, PlotRange -> All, Sequence @@ base],
    QuantilePlot[r, tDist, PlotStyle -> Directive[c2, PointSize[0.008]],
      FrameLabel -> {"Student-t quantiles", "empirical quantiles"}, PlotRange -> All, Sequence @@ base]}, ImageSize -> 880];
(* The QQ plot would embed every sorted return as an exact vector coordinate; rasterise it. *)
Export[FileNameJoin[{figDir, "f1_2_qq_normal_student_t.pdf"}], Rasterize[qq, ImageResolution -> 200]];
Export[FileNameJoin[{figDir, "f1_2_qq_normal_student_t.png"}], qq, ImageResolution -> 200]; Print["figure f1_2 (raster)"];

(* F1-3 ACF panels *)
iid = 1.96/Sqrt[n];
acfPanel[vals_, title_, extra_ : {}] := Show[
   ListPlot[vals, Filling -> Axis, PlotStyle -> Directive[Black, PointSize[0.006]],
     FillingStyle -> GrayLevel[0.4], PlotRange -> {{0, 102}, {-0.2, 0.6}}],
   Graphics[{grey, Dashed, Line[{{0, iid}, {101, iid}}], Line[{{0, -iid}, {101, -iid}}]}], extra,
   FrameLabel -> {"lag (sessions)", "autocorrelation"}, PlotLabel -> title, Sequence @@ base];
robustBand = ListLinePlot[{1.96 seR, -1.96 seR}, PlotStyle -> Directive[c2, Thick]];
f3 = Legended[GraphicsRow[{acfPanel[acfR, "signed returns r", robustBand], acfPanel[acfA, "|r|"],
     acfPanel[acfS, "r\.b2"]}, ImageSize -> 1200],
   legend[{{Directive[grey, Dashed], "\[PlusMinus]1.96/\[Sqrt]n (i.i.d.)"},
     {Directive[c2, Thick], "\[PlusMinus]1.96 ARCH-robust s.e."}}]];
save["f1_3_autocorrelation", f3];

(* F1-4 memory: ACF of |r| log-log vs synthetic GARCH, and DFA *)
syn = py["memory"]["synthetic_garch_contrast"];
lags = Range[100];
ll = ScalingFunctions -> {"Log", "Log"};
synBand[key_, col_] := {ListPlot[Transpose[{lags, syn[key]["acf_abs_mean_1_to_100"]}], Joined -> True,
     PlotStyle -> Directive[col, Thick], ll],
   ListPlot[{Select[Transpose[{lags, syn[key]["acf_abs_q05_1_to_100"]}], #[[2]] > 0 &],
      Transpose[{lags, syn[key]["acf_abs_q95_1_to_100"]}]}, Joined -> True, PlotStyle -> Directive[col, Dashed], ll]};
accLog = Show[ListPlot[Select[Transpose[{lags, acfA}], #[[2]] > 0 &], PlotStyle -> Directive[Black, PointSize[0.012]], ll],
   Sequence @@ synBand["persistence_0.98", c1], Sequence @@ synBand["persistence_0.99", c3],
   PlotRange -> {Log[{1, 100}], Log[{0.003, 0.8}]}, FrameLabel -> {"lag (sessions)", "ACF of |r|"}, Sequence @@ base];
SeedRandom[20261212];
{hShuf, sizesS, flS} = dfaFit[RandomSample[Abs[r]]];
fmt[x_] := ToString[NumberForm[x, {3, 2}], OutputForm];
dfaPanel = ListPlot[{Transpose[{dfaSizes, dfaFl}], Transpose[{sizesS, flS}]},
   PlotStyle -> {Directive[Black, PointSize[0.012]], Directive[grey, PointSize[0.012]]}, ll,
   PlotLegends -> Placed[{"|r|: H = " <> fmt[hAbs], "shuffled |r|: H = " <> fmt[hShuf]}, {Left, Top}],
   FrameLabel -> {"window size n", "DFA fluctuation F(n)"}, Sequence @@ base];
f4 = Legended[GraphicsRow[{accLog, dfaPanel}, ImageSize -> 900],
   legend[{{Directive[Black, Dotted, Thick], "S&P 500 development sample (points)"},
     {Directive[c1, Thick], "GARCH(1,1), \[Alpha]+\[Beta] = 0.98 (mean, 5-95%)"},
     {Directive[c3, Thick], "GARCH(1,1), \[Alpha]+\[Beta] = 0.99 (mean, 5-95%)"}}]];
save["f1_4_memory_acf_dfa", f4];

(* F1-5 leverage *)
ci60 = py["leverage"]["block_95ci_lag1_lag5_avg1to5_r2"]["60"];
levPanel = Show[ListPlot[{Transpose[{Range[20], lev}], Transpose[{Range[20], rev}]},
    PlotStyle -> {Directive[c2, PointSize[0.014]], Directive[grey, PointSize[0.012]]}, Joined -> False],
   Graphics[{c2, Thick, Line[{{1, ci60[[1, 1]]}, {1, ci60[[2, 1]]}}], Line[{{5, ci60[[1, 2]]}, {5, ci60[[2, 2]]}}]}],
   Graphics[{GrayLevel[0.3], Line[{{0, 0}, {21, 0}}]}],
   FrameLabel -> {"lag k (sessions)", "correlation"},
   PlotRange -> {{0, 21}, {-0.25, 0.1}}, Sequence @@ base];

newsPanel = BarChart[10^4 decMeanRV, ChartStyle -> c1,
   ChartLabels -> (ToString /@ Range[10]),
   FrameLabel -> {"decile of r(t) (1 = most negative)", "mean next-5-session RV\.b2 (\[Times]10\:2074)"},
   Sequence @@ base];
save["f1_5_leverage_news_impact", Legended[GraphicsRow[{levPanel, newsPanel}, ImageSize -> 900],
   Placed[PointLegend[{c2, grey}, {"corr(r(t), r(t+k)\.b2); bars: 95% block bootstrap CI (block 60)",
      "corr(r(t)\.b2, r(t+k))"}, LegendLayout -> "Row"], Below]]];

(* F1-6 Hill plots *)
ks = Range[10, 300, 2];
hillPlot = ListLinePlot[{Transpose[{ks, hillAlpha[-r, #] & /@ ks}], Transpose[{ks, hillAlpha[r, #] & /@ ks}]},
   PlotStyle -> {Directive[c2, Thick], Directive[c1, Thick]}, PlotLegends -> {"left tail (losses)", "right tail (gains)"},
   FrameLabel -> {"k (order statistics used); dashed: k = 2% of n", "Hill tail index \[Alpha]"},
   PlotRange -> {All, {1, 6}}, Epilog -> {GrayLevel[0.6], Dashed, Line[{{k2, 1}, {k2, 6}}]}, Sequence @@ base];
save["f1_6_hill_tail_index", hillPlot];

(* F1-7 physics features: Spearman correlations with block-252 intervals, and tercile means *)
pyPhys = py["physics"]["features"];
spPanel[idx_, title_] := Module[{pts, bars},
   pts = Table[{phys[physics[[i]]]["spearman_with_rv22_past_and_rv5_target"][[idx]], -i}, {i, 16}];
   bars = Table[With[{ci = pyPhys[physics[[i]]]["spearman_block_95ci"]["252"]},
      {grey, Line[{{ci[[1, idx]], -i}, {ci[[2, idx]], -i}}]}], {i, 16}];
   Show[Graphics[{bars, {GrayLevel[0.3], Dashed, Line[{{0, 0}, {0, -17}}]}}],
    ListPlot[pts, PlotStyle -> Directive[c1, PointSize[0.018]]],
    Frame -> True, FrameTicks -> {{Table[{-i, physics[[i]]}, {i, 16}], None}, {Automatic, None}},
    FrameLabel -> {"Spearman \[Rho] (95% block bootstrap, block 252)", None}, PlotLabel -> title,
    PlotRange -> {{-0.8, 0.8}, {-16.7, -0.3}}, AspectRatio -> 1.2, ImageSize -> 430,
    FrameStyle -> Directive[Black, 10]]];
save["f1_7_physics_spearman", GraphicsRow[{spPanel[1, "with trailing RV22 (same origin)"],
    spPanel[2, "with next-5-session RV (target)"]}, ImageSize -> 900]];
tercPanel[f_] := Module[{m = phys[f]["tercile_means_low_mid_high"], ci = pyPhys[f]["tercile_block_95ci"]["252"]},
   Show[ListPlot[Transpose[{{1, 2, 3}, m}], PlotStyle -> Directive[c1, PointSize[0.03]]],
    Graphics[Table[{grey, Thick, Line[{{i, ci[[1, i]]}, {i, ci[[2, i]]}}]}, {i, 3}]],
    Frame -> True, FrameTicks -> {{Automatic, None}, {{{1, "low"}, {2, "mid"}, {3, "high"}}, None}},
    FrameLabel -> {"trailing RV22 tercile", f}, PlotRange -> {{0.5, 3.5}, All}, ImageSize -> 260, Axes -> False,
    FrameStyle -> Directive[Black, 10]]];
save["f1_8_physics_by_volatility_tercile",
  GraphicsGrid[Partition[tercPanel /@ {"hurst_abs_r_252", "hurst_abs_r_504", "hurst_r_504",
       "pe_abs_r_252_m3", "pe_abs_r_504_m4", "pe_r_252_m4", "diff_centered_252", "diff_raw_252", "diff_centered_504"}, 3],
   ImageSize -> 900]];
Print["done"];
