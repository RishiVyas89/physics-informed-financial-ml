# EGARCH with Student-t innovations: are multi-step variance forecasts finite?

Prepared 2026-12-12 for the decision on candidate A5_EGARCH111_t. The numerical checks are in [test_oi1_egarch.py](../../python/finance/test_oi1_egarch.py), with results in `results/tables/finance/oi1_egarch_simulation.json`. **Decision (2026-12-12): option A, EGARCH-GED.** It is recorded as D-A5 in [protocol_clarifications.md](protocol_clarifications.md); the ν lower bound is to be fixed in protocol v1.0. The GED simulation is verified in `test_oi1_egarch.py`: Monte Carlo matches exact quadrature moments at ν = 1.05, 1.4 and 2.

## 1. Result

**For h ≥ 2, E[σ²_{t+h} | F_t] and E[σ_{t+h} | F_t] are infinite under EGARCH(1,1) with Student-t innovations, for every ν and for all realistic parameters.** The only exception is α ≤ −|γ|, i.e. volatility falling after large shocks of either sign. Your reasoning is correct: the Student-t has no moment generating function.

## 2. Derivation

Write g(z) = α(|z| − c) + γz, where c = E|z|, and take z_t i.i.d. with unit variance and a symmetric density f. The recursion is ln σ²_{t+1} = ω + g(z_t) + β ln σ²_t. Given F_t, ln σ²_{t+1} is known. Iterating, for h ≥ 2:

  ln σ²_{t+h} = a_h + Σ_{j=1}^{h−1} β^{h−1−j} g(z_{t+j}),  with a_h = ω(1 + β + … + β^{h−2}) + β^{h−1} ln σ²_{t+1} known at t.

Take any p > 0. Because the z_{t+j} are independent of F_t and of each other, and every factor is non-negative (Tonelli):

  E[σ^p_{t+h} | F_t] = e^{p a_h / 2} · Π_{j=1}^{h−1} M(p β^{h−1−j} / 2),  where M(s) = E[e^{s g(z)}] ∈ (0, ∞].

The factor with j = h − 1 has s = p/2 > 0, whatever β is. Splitting by the sign of z and using symmetry:

  M(s) = e^{−sαc} [ ∫₀^∞ e^{s(α+γ)x} f(x) dx + ∫₀^∞ e^{s(α−γ)x} f(x) dx ].

For the standardised t, f(x) ~ C x^{−(ν+1)} as x → ∞. So ∫₀^∞ e^{kx} f(x) dx = ∞ for every k > 0. Hence M(p/2) = ∞ as soon as α + γ > 0 or α − γ > 0. Every other factor is strictly positive, so the product is ∞.

**Conclusion.** For h ≥ 2 and any p > 0, E[σ^p_{t+h} | F_t] = ∞ unless α ≤ −|γ|. This covers p = 2, the conditional variance, and p = 1, the conditional volatility. With β < 0 the alternating signs make the condition stricter still.

**Both forecast mappings are therefore infinite for A5:**
- The primary mapping sqrt(Σ_h E σ²_{t+h}) is infinite through its h = 2 term.
- The secondary mapping E[sqrt(Σ_h r²_{t+h})] ≥ E|r_{t+2}| = E[σ_{t+2}] · E|z| = ∞, because σ_{t+2} is independent of z_{t+2}.

The one-step forecast σ²_{t+1} is finite (it is known at t). So are E[ln σ²_{t+h}] and the likelihood itself, so the model can be estimated. Only the 5-session forecast breaks.

**Gaussian innovations are fine.** M(s) has the closed form e^{−sαc}[e^{(a+b)²/2}Φ(a+b) + e^{(a−b)²/2}Φ(a−b)], with a = sα and b = sγ. It is finite for every s, so A4 is unaffected. The simulator's Gaussian Monte Carlo matches this exact value: z-scores 3.4, −1.1 and 1.1 at 10⁴, 10⁵ and 10⁶ paths.

## 3. Why simulation would hide the problem

Take synthetic parameters α = 0.15, γ = −0.08 and ν = 6, as in the test. The truncated expectation of the h = 2 factor, ∫_{|z|<M} e^{α|z|+γz} f(z) dz, behaves like this:

| M | 10 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| ∫ over \|z\| < M | 1.1293 | 1.1296 | 1.1673 | 2.3×10⁶ | 1.6×10²⁴ |

The divergence comes from |z| above roughly 100, where the standardised t₆ has probability of order 10⁻¹¹. A simulation with 10⁴–10⁶ paths almost never draws there. It returns a finite number that looks converged: Σ E σ² estimated at 5.961, 5.956 and 5.957 at 10⁴, 10⁵ and 10⁶ paths, with a narrow spread across seeds. That number is not an estimate of anything defined.

So any A5 forecast produced by simulation would be an arbitrary truncation that depends on the number of paths, and it would pass a naive convergence check. This is exactly why it must not be used as specified.

## 4. Options for replacing A5 (for your approval)

| Option | What it means | For | Against |
|---|---|---|---|
| **A. EGARCH-GED** (Nelson 1991 used GED innovations) | Replace A5 with "A5′ EGARCH(1,1,1) with unit-variance GED innovations, shape ν", constrained to ν > 1 (for example ν ∈ [1.05, 500]). arch supports `dist="ged"`; its default bound ν ≥ 1.01 would need tightening to keep forecasts well behaved | The GED density decays like exp(−½\|x/λ\|^ν). For ν > 1 its moment generating function is finite everywhere, so every E σ^p_{t+h} is finite. Tails are still heavier than Gaussian when ν < 2, so it keeps the "heavy-tailed EGARCH" role A5 was meant to play | A model swap that has to be pre-specified now, before any F3 fit. As ν → 1 (Laplace) the factor M(s) stays finite only for small s, and Monte Carlo becomes slow to converge near the bound. The GED E\|z\| = Γ(2/ν)/sqrt(Γ(1/ν)Γ(3/ν)) is verified by quadrature; arch's centring again needs the ω mapping |
| **B. Drop A5** | The F3 candidates become A1–A4; the selection rule is unchanged | Simplest. No new model or bound to justify. Fewer candidates in the inner-validation selection | Loses a heavy-tailed asymmetric log-variance model. Heavy tails stay represented by A1/A3 (t) and asymmetry by A2–A4 |
| C. Keep EGARCH-t with a different mapping (e.g. exp(E ln σ²) or a median) | | Keeps the model | A5 would then answer a different forecasting question from every other candidate, which breaks like-for-like comparison. **Not recommended** |
| D. Truncate the t innovations | | Makes the moments finite | Requires an arbitrary truncation point, which is a new, unprincipled tuning choice. **Not recommended** |

**Related point either way: the centring convention.** Under t or GED, arch centres |z| with √(2/π), while the protocol says E|z| under the innovation distribution. The two are the same model with ω_arch = ω + α(√(2/π) − E|z|). This is a reparameterisation, not a model change, and the seeded simulator handles both. I suggest recording it as a clarification in v1.0: report ω in the protocol's centring, and map it to arch's centring for estimation.

**F5 is unaffected.** The one-step VaR/ES uses only σ²_{t+1}, which is finite under any of the options.

## Reference

Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns: a new approach. *Econometrica* 59(2), 347–370. doi:10.2307/2938260 (verified via Crossref, 2026-12-12).
