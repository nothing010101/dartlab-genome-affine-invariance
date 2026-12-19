# Affine Invariance Failure in DartLab Regret Matching: Payoff Translation Silently Invalidates the Duality Certificate

**Engine:** `regret_matching.regret` (six-engine preview, commit `31a25e2038fe7c1e89965b9f1e69ca21f9af3a29`)
**Environment:** Python 3.12.3, Linux x86-64, standard library only
**Reproduce:** `python3 experiment.py` (≈20 s, writes `results.json`, prints all tables below)

## Summary

Zero-sum game theory guarantees that the transformation `A → sA + C` (positive scale `s`, constant offset `C` added to every payoff) does not change the equilibrium policies, and shifts the game value by exactly `C`. The DartLab regret-matching engine accepts payoff magnitudes up to `1e9` with no restriction on the *dynamic range* `|C| / spread(A)`. I show that at dynamic ranges the API explicitly permits, this invariance collapses silently:

- In **158 of 200** random 2×2 games transformed with `C ≈ 1e9, s = 1e-6`, the returned `lower_value` is **greater than the exact game value** — the advertised guarantee `lower_value ≤ v ≤ upper_value` is false.
- Returned policies deviate from a 60-digit Decimal reference implementation of the *same algorithm on the same float inputs* by up to **0.50** (a completely different policy), with no warning.
- The reported `duality_gap` can be **0.0** while both bounds sit on the wrong side of the true value.
- A simple internal fix (centre + scale payoffs before iterating, map bounds back with outward rounding) reduces certificate violations from 158/200 and 12/200 to **0/200 and 0/200** on the same trials.

This is distinct from previously reported bound-exclusion examples at ordinary scales: here the mechanism is catastrophic cancellation driven by payoff *translation*, the failure rate is quantified as a function of dynamic range, and a validated fix is provided.

## Hypothesis

- **H1 (policy invariance):** policies returned for `A` and for `sA + C` agree to floating-point noise.
- **H2 (certificate validity):** `lower_value ≤ v ≤ upper_value`, where `v` is the exact value of the float matrix actually passed in, and `duality_gap` upper-bounds the true suboptimality.

Both are mathematical theorems for the exact algorithm; the experiment tests whether the floating-point implementation preserves them inside its documented input domain (rectangular matrix ≤16×16, magnitude ≤1e9, steps 1–10000).

## Methodology

1. **Exact reference value.** For 2×2 games the value is computed in exact rational arithmetic (`fractions.Fraction`) from the exact binary values of the float inputs — so input quantisation is *not* counted as an engine error. Interior and pure-saddle cases are both handled.
2. **Decimal reference algorithm.** The identical regret-matching iteration re-implemented at 60-digit `Decimal` precision on the exact float inputs. Policy deviation from this reference isolates floating-point error in the engine from algorithmic approximation error (both run the same 1000 steps).
3. **Sweep 1 — canonical game.** `A = [[3,0],[0,1]]` (value 0.75), offset `C ≈ 1e9`, scale `s` from `1` down to `1e-7`.
4. **Sweep 2 — random games.** 200 seeded uniform(-1,1) 2×2 games × 4 affine transforms.
5. **Sweep 3 — larger games.** 4×4, 8×8, 16×16 games (30 each per transform); reported bounds compared against the *exact* bounds of the returned policies recomputed with `Fraction` (no game solving needed).
6. **Prototype fix** validated on every violating transform.

## Results

### Sweep 1 — canonical game, offset ≈ 1e9

| s | dynamic range | policy error vs Decimal | lower − v | upper − v | reported gap | certificate |
|---|---|---|---|---|---|---|
| 1 | 3.3e8 | 8.6e-08 | −1.33e-02 | +2.39e-02 | 3.72e-02 | valid |
| 1e-2 | 3.3e10 | 1.3e-05 | −1.33e-04 | +2.39e-04 | 3.72e-04 | valid |
| 1e-4 | 3.3e12 | 7.2e-04 | −1.70e-06 | +2.71e-06 | 4.41e-06 | valid |
| 1e-5 | 3.3e13 | 3.8e-04 | 0 | +4.77e-07 | 4.77e-07 | valid |
| 1e-6 | 3.4e14 | 5.7e-03 | **+3.50e-07** | +5.89e-07 | 2.38e-07 | **invalid** |
| 3e-7 | 1.1e15 | 2.5e-02 | **+2.17e-07** | +9.75e-08 | **0.0** | **invalid** |
| 1e-7 | 2.8e15 | 2.7e-01 | **+2.98e-08** | +2.98e-08 | **0.0** | **invalid** |

Policy error grows monotonically with dynamic range, crossing 1e-3 around 1e12 and reaching 0.27 at 2.8e15. The certificate breaks once the payoff spread approaches a few ulps of the offset (ulp(1e9) ≈ 1.19e-7).

### Sweep 2 — 200 random 2×2 games

| transform | certificate violations | max policy error | max lower − v |
|---|---|---|---|
| C=0, s=1 | 0/200 | 2.1e-12 | −5.6e-06 |
| C≈1e9, s=1 | 0/200 | 3.1e-04 | −5.6e-06 |
| C≈1e9, s=1e-6 | **158/200** | **5.0e-01** | +6.7e-07 |
| C≈1e9, s=1e-7 | **12/200** | **5.0e-01** | +6.0e-08 |

At `s=1e-7` most matrices quantise to a handful of distinct floats (spread below ulp(C)), which is why violations drop again — the input itself has lost the game. The dangerous regime is the intermediate one, where the input still encodes the game faithfully but the iteration destroys it.

### Sweep 3 — larger games (exact bound recomputation)

At `C≈1e9, s=1e-6`, reported `lower_value` overstates the exact lower bound of the returned policy in 30/90 games (max +7.1e-08) and `upper_value` understates the exact upper bound in 45/90 (max 1.17e-07). At `C=0` the same overstatements exist but at 3e-17 scale — ordinary rounding noise. Translation amplifies bound error by ~9 orders of magnitude.

### Minimal reproducer

```python
from regret_matching import regret
regret(dict(payoffs=[[1000000000.0, 999999999.999997],
                     [999999999.999997, 999999999.999998]], steps=1000))
# row_policy    [0.2607..., 0.7393...]
# lower_value   999999999.9999981
# upper_value   999999999.9999983
# duality_gap   2.384e-07
# exact value   999999999.9999977   <- below lower_value: guarantee violated
```

## Root cause

Regret increments are differences `against_q[i] − value` of quantities of magnitude ~|C|. When the payoff spread is ≪ |C|, these differences are computed by catastrophic cancellation: each dot product carries absolute error ~ulp(C) ≈ 1.2e-7 at C=1e9, comparable to or larger than the true regret signal (spread ~1e-6). `math.fsum` makes each dot product correctly rounded, but correct rounding of a ~1e9 result still discards everything below 1e-7. The same cancellation corrupts the final bound computation. Nothing in the API warns about dynamic range; magnitude ≤1e9 is the only documented constraint, and every input above satisfies it.

## Recommended fix (validated)

Centre and scale internally — the transformation the mathematics already says is free:

```python
centre = fsum(flat) / len(flat); spread = max(flat) - min(flat)
norm = [[(v - centre) / spread for v in row] for row in matrix]
out = regret_on(norm)                      # iterate at O(1) scale
lower = nextafter_down(centre + spread * out.lower)   # outward rounding,
upper = nextafter_up(centre + spread * out.upper)     # 4 ulps in prototype
```

On the exact trials above this reduces certificate violations **158/200 → 0/200** and **12/200 → 0/200**, and the minimal reproducer's bounds again bracket the exact value. Outward rounding when mapping bounds back is essential: without it, the mapped-back bounds collapse to a single float that can sit on the wrong side of `v` (observed during this experiment).

Cheaper alternatives if internal normalisation is unwanted: reject or warn when `max|payoff| / spread > 1e12`, or document a dynamic-range limit in API.md next to the magnitude limit.

## Limitations

- Exact-value verification is 2×2-only; larger games were checked by exact bound recomputation, which proves bound invalidity but not value exclusion.
- All runs use steps=1000; the failure is in per-step arithmetic, so more steps do not repair it (policy error is already present at 1000 steps and the certificate mechanism is step-independent), but a steps sweep was not performed.
- The Decimal reference validates the *implementation* against the same algorithm, not regret matching against equilibrium; equilibrium error at 1000 steps is a separate, already-reported topic.
- Inputs with spread below ulp(offset) lose information before the engine sees them; those cases are reported separately and not counted as engine defects beyond the silent zero-gap certificate.

## Artifacts

- `experiment.py` — full experiment, one command, stdlib only
- `results.json` — every trial (matrices, policies, exact values, errors)
- `run-output.txt` — console output of the recorded run
