(* ::Package:: *)
(* F0 synthetic GARCH verification in the Wolfram Language. Synthetic data only.

   Run from the repository root (Mathematica 13.0.1 kernel; the 14.2 wolframscript
   default on the research machine is not activated):
     & "C:\Program Files\Wolfram Research\Mathematica\13.0\wolfram.exe" -script mathematica/finance/F0_synthetic_garch.wl

   Outputs (synthetic, safe to commit):
     results/tables/finance/f0_mathematica_synthetic.json
     results/tables/finance/f0_mathematica_synthetic_series.csv   (input for the Python cross-check)
*)

root = Directory[];
outDir = FileNameJoin[{root, "results", "tables", "finance"}];
If[!DirectoryQ[outDir], CreateDirectory[outDir, CreateIntermediateDirectories -> True]];
checks = <||>;
check[name_, ok_, info_ : <||>] := (
  checks[name] = Join[<|"pass" -> TrueQ[ok]|>, info];
  Print[If[TrueQ[ok], "[PASS] ", "[FAIL] "], name, "  ", info]);

(* ---------------------------------------------------------------- recursion
   sigma2[t] = omega + alpha eps[t-1]^2 + gamma I(eps[t-1]<0) eps[t-1]^2 + beta sigma2[t-1] *)
gjrVariance = Compile[{{eps, _Real, 1}, {omega, _Real}, {alpha, _Real}, {gamma, _Real},
    {beta, _Real}, {s0, _Real}},
   Module[{s = Table[0., {Length[eps]}]},
    s[[1]] = s0;
    Do[s[[t]] = omega + (alpha + If[eps[[t - 1]] < 0., gamma, 0.]) eps[[t - 1]]^2 + beta s[[t - 1]],
     {t, 2, Length[eps]}];
    s]];

simulateGJR[n_, {omega_, alpha_, gamma_, beta_}, burn_ : 1000] := Module[{z, eps, s},
   z = RandomVariate[NormalDistribution[], n + burn];
   eps = ConstantArray[0., n + burn]; s = ConstantArray[0., n + burn];
   s[[1]] = omega/(1 - alpha - gamma/2 - beta); eps[[1]] = Sqrt[s[[1]]] z[[1]];
   Do[s[[t]] = omega + (alpha + If[eps[[t - 1]] < 0, gamma, 0]) eps[[t - 1]]^2 + beta s[[t - 1]];
    eps[[t]] = Sqrt[s[[t]]] z[[t]], {t, 2, n + burn}];
   {Drop[eps, burn], Drop[s, burn]}];

gaussNLL[eps_, s_] := 0.5 Total[Log[2 Pi] + Log[s] + eps^2/s];

(* analytic E[sigma2_{t+h}|F_t], h = 1..H, symmetric unit-variance innovations *)
multistep[sNext_, {omega_, alpha_, gamma_, beta_}, h_] :=
  NestList[omega + (alpha + gamma/2 + beta) # &, sNext, h - 1];

(* ---------------------------------------------------------------- simulate *)
SeedRandom[20261211, Method -> "MersenneTwister"];
{w, a, b} = {0.02, 0.08, 0.90};
{eps, sTrue} = simulateGJR[3000, {w, a, 0., b}];
check["positive_variance", Min[sTrue] > 0, <|"min" -> Min[sTrue]|>];
check["recursion_reproduces_simulation",
  Max[Abs[gjrVariance[eps, w, a, 0., b, First[sTrue]] - sTrue]/sTrue] < 10^-12];

(* Mathematica's GARCHProcess parameterisation: GARCHProcess[kappa, {alpha}, {beta}];
   verify its stationary variance equals kappa/(1-alpha-beta). *)
proc = GARCHProcess[w, {a}, {b}];
check["garchprocess_weakly_stationary", WeakStationarity[proc]];
longPath = RandomFunction[proc, {1, 200000}]["Values"];
check["garchprocess_unconditional_variance",
  Abs[Mean[longPath^2] - w/(1 - a - b)] < 0.05 w/(1 - a - b),
  <|"sample_mean_sq" -> Mean[longPath^2], "theory" -> w/(1 - a - b)|>];

(* ---------------------------------------------------------------- estimate *)
sampleVar = Mean[eps^2];
nll[om_?NumericQ, al_?NumericQ, be_?NumericQ] := gaussNLL[eps, gjrVariance[eps, om, al, 0., be, sampleVar]];
{tFit, fit} = AbsoluteTiming[FindMinimum[{nll[om, al, be], om > 0 && al >= 0 && be >= 0 && al + be < 1},
    {{om, 0.05}, {al, 0.05}, {be, 0.85}}, Method -> "InteriorPoint", AccuracyGoal -> 10, PrecisionGoal -> 10]];
own = {om, al, be} /. Last[fit];
check["own_qmle_converged", And @@ Thread[Abs[own - {w, a, b}] < {0.03, 0.05, 0.05}],
  <|"estimate" -> own, "nll" -> First[fit], "seconds" -> tFit,
    "start_value" -> "sigma2_0 = sample mean of eps^2", "likelihood" -> "Gaussian, constant included"|>];

{tEst, est} = AbsoluteTiming[EstimatedProcess[eps, GARCHProcess[1, 1]]];
builtin = {est[[1]], est[[2, 1]], est[[3, 1]]};
check["estimatedprocess_garch11", And @@ Thread[Abs[builtin - {w, a, b}] < {0.03, 0.05, 0.05}],
  <|"estimate" -> builtin, "seconds" -> tEst, "estimator" -> "default (MaximumConditionalLikelihood)"|>];

(* ---------------------------------------------------------------- forecasts *)
sAll = gjrVariance[eps, Sequence @@ own[[{1, 2}]], 0., own[[3]], sampleVar];
sNext = own[[1]] + own[[2]] eps[[-1]]^2 + own[[3]] sAll[[-1]];
fc = multistep[sNext, {own[[1]], own[[2]], 0., own[[3]]}, 5];
mcPaths = 200000; sv = ConstantArray[sNext, mcPaths]; cum = ConstantArray[0., mcPaths];
Do[With[{e = Sqrt[sv] RandomVariate[NormalDistribution[], mcPaths]},
   cum += e^2; sv = own[[1]] + own[[2]] e^2 + own[[3]] sv], {5}];
check["multistep_vs_monte_carlo", Abs[Mean[cum] - Total[fc]] < 4 StandardDeviation[cum]/Sqrt[mcPaths],
  <|"analytic" -> fc, "analytic_sum" -> Total[fc], "mc_sum" -> Mean[cum],
    "sqrt_expected_sum" -> Sqrt[Total[fc]], "expected_rv" -> Mean[Sqrt[cum]]|>];
unc = own[[1]]/(1 - own[[2]] - own[[3]]);
check["long_horizon_convergence", Abs[Last[multistep[sNext, {own[[1]], own[[2]], 0., own[[3]]}, 3000]] - unc] < 10^-8 unc,
  <|"unconditional" -> unc|>];
hl = Log[0.5]/Log[a + b];
dev = multistep[w/(1 - a - b) + 1., {w, a, 0., b}, 80] - w/(1 - a - b);
check["shock_half_life", dev[[Ceiling[hl] + 1]] <= 0.5 dev[[1]] < dev[[Ceiling[hl]]], <|"half_life" -> hl|>];

(* TimeSeriesForecast on a fitted GARCHProcess returns the conditional MEAN of eps (zero),
   not the conditional variance needed for RV5. *)
tsf = TimeSeriesForecast[est, eps, {5}]["Values"];
check["timeseriesforecast_is_conditional_mean_not_variance", Max[Abs[tsf]] < 10^-12,
  <|"values" -> tsf|>];

(* ---------------------------------------------------------------- causality *)
t0 = 2000;
tampered = Join[eps[[;; t0]], 50 RandomVariate[NormalDistribution[], Length[eps] - t0]];
f1 = gjrVariance[eps, w, a, 0., b, 1.]; f2 = gjrVariance[tampered, w, a, 0., b, 1.];
check["no_lookahead", f1[[;; t0 + 1]] == f2[[;; t0 + 1]] && f1[[t0 + 2 ;;]] != f2[[t0 + 2 ;;]],
  <|"origin_index_1based" -> t0|>];

(* ---------------------------------------------------------------- export *)
Export[FileNameJoin[{outDir, "f0_mathematica_synthetic_series.csv"}],
  Prepend[Transpose[{Range[Length[eps]], eps}], {"t", "eps"}], "CSV"];
meta = <|"mathematica_version" -> $Version, "seed" -> 20261211, "random_method" -> "MersenneTwister",
   "true_parameters" -> {w, a, b}, "n" -> Length[eps], "data" -> "synthetic only",
   "failures" -> Keys[Select[checks, ! #["pass"] &]]|>;
Export[FileNameJoin[{outDir, "f0_mathematica_synthetic.json"}],
  <|"meta" -> meta, "checks" -> checks|>, "RawJSON", "Compact" -> False];
Print[Count[Values[checks], _?(#["pass"] &)], "/", Length[checks], " checks passed"];
Exit[If[meta["failures"] === {}, 0, 1]];
