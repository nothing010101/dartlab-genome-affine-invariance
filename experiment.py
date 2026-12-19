#!/usr/bin/env python3
"""Affine-invariance / certificate-validity audit of DartLab regret_matching.

Reproduce:  python3 experiment.py            (writes results.json, prints tables)
Engine under test is imported read-only from the cloned preview release.
"""
import json, math, random, sys
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "dartlab/engines/six-engine-preview"
sys.path.insert(0, str(ENGINE))
from regret_matching import regret  # noqa: E402

getcontext().prec = 60

def exact_value_2x2(m):
    """Exact game value of the *float inputs actually passed*, via Fraction."""
    (a, b), (c, d) = [[Fraction(v) for v in r] for r in m]
    den = a - b - c + d
    if den != 0:
        p = (d - c) / den; q = (d - b) / den
        if 0 <= p <= 1 and 0 <= q <= 1:
            return (a * d - b * c) / den
    lower = max(min(a, b), min(c, d)); upper = min(max(a, c), max(b, d))
    assert lower == upper, "no pure saddle and no interior solution"
    return lower

def decimal_reference(m, steps):
    """Same regret-matching algorithm in 60-digit Decimal on exact float inputs."""
    M = [[Decimal(v) for v in r] for r in m]
    cols = list(zip(*M)); nr, nc = len(M), len(cols)
    def policy(reg):
        pos = [max(Decimal(0), v) for v in reg]; tot = sum(pos)
        return [v / tot for v in pos] if tot else [Decimal(1) / len(pos)] * len(pos)
    def dot(a, b): return sum(x * y for x, y in zip(a, b))
    r = [Decimal(0)] * nr; c = [Decimal(0)] * nc
    rows = [Decimal(0)] * nr; columns = [Decimal(0)] * nc
    for _ in range(steps):
        p, q = policy(r), policy(c)
        aq = [dot(row, q) for row in M]; ap = [dot(col, p) for col in cols]
        val = dot(p, aq)
        for i, v in enumerate(aq): r[i] += v - val; rows[i] += p[i]
        for j, v in enumerate(ap): c[j] += val - v; columns[j] += q[j]
    p = [v / steps for v in rows]; q = [v / steps for v in columns]
    lower = min(dot(col, p) for col in cols); upper = max(dot(row, q) for row in M)
    return dict(row_policy=[float(v) for v in p], column_policy=[float(v) for v in q],
                lower=lower, upper=upper)

def centered_fix(m, steps):
    """Prototype fix: centre+scale payoffs before iterating, map bounds back."""
    flat = [v for r in m for v in r]
    centre = math.fsum(flat) / len(flat)
    spread = max(flat) - min(flat)
    if spread == 0:
        return regret(dict(payoffs=m, steps=steps))
    norm = [[(v - centre) / spread for v in r] for r in m]
    out = regret(dict(payoffs=norm, steps=steps))
    out = dict(out)
    lo = centre + spread * out['lower_value']
    hi = centre + spread * out['upper_value']
    for _ in range(4):  # outward rounding: mapped-back bounds must stay guarantees
        lo = math.nextafter(lo, -math.inf); hi = math.nextafter(hi, math.inf)
    out['lower_value'], out['upper_value'] = lo, hi
    out['duality_gap'] = spread * out['duality_gap']
    return out

def audit(m, steps=1000):
    out = regret(dict(payoffs=m, steps=steps))
    ref = decimal_reference(m, steps)
    v = exact_value_2x2(m)
    spread = max(max(r) for r in m) - min(min(r) for r in m)
    return dict(
        matrix=m, steps=steps, spread=spread,
        row_policy=out['row_policy'], column_policy=out['column_policy'],
        policy_error_vs_decimal=max(
            max(abs(a - b) for a, b in zip(out['row_policy'], ref['row_policy'])),
            max(abs(a - b) for a, b in zip(out['column_policy'], ref['column_policy']))),
        lower_value=out['lower_value'], upper_value=out['upper_value'],
        duality_gap=out['duality_gap'],
        exact_value=float(v),
        lower_minus_exact=float(Fraction(out['lower_value']) - v),
        upper_minus_exact=float(Fraction(out['upper_value']) - v),
        certificate_valid=bool(Fraction(out['lower_value']) <= v <= Fraction(out['upper_value'])),
    )

def main():
    results = {}
    base = [[3.0, 0.0], [0.0, 1.0]]   # exact value 0.75, equilibrium row (0.25, 0.75)
    # --- Sweep 1: fixed huge offset, shrinking payoff spread -------------
    sweep = []
    for s in [1.0, 1e-2, 1e-4, 1e-5, 1e-6, 3e-7, 1e-7]:
        C = 1e9 - 3 * s
        m = [[C + v * s for v in r] for r in base]
        a = audit(m); a['scale'] = s; a['offset'] = C
        a['dynamic_range'] = abs(C) / a['spread'] if a['spread'] else None
        sweep.append(a)
    results['offset_sweep'] = sweep
    print("== Sweep 1: offset C~1e9, spread = 3s ==")
    print(f"{'s':>8} {'dyn.range':>10} {'policy_err':>11} {'lower-v':>12} {'upper-v':>12} {'gap':>12} valid")
    for a in sweep:
        print(f"{a['scale']:8.0e} {a['dynamic_range']:10.2e} {a['policy_error_vs_decimal']:11.3e} "
              f"{a['lower_minus_exact']:12.3e} {a['upper_minus_exact']:12.3e} {a['duality_gap']:12.3e} {a['certificate_valid']}")

    # --- Sweep 2: random games, offset vs no offset ----------------------
    rng = random.Random(20261219)
    trials = []
    for t in range(200):
        g = [[rng.uniform(-1, 1) for _ in range(2)] for _ in range(2)]
        for C, s in [(0.0, 1.0), (1e9 - 1, 1.0), (1e9 - 1e-5, 1e-6), (1e9 - 1e-6, 1e-7)]:
            m = [[C + v * s for v in r] for r in g]
            if max(max(r) for r in m) > 1e9: continue
            a = audit(m); a.update(trial=t, offset=C, scale=s)
            trials.append(a)
    results['random_trials'] = trials
    print("\n== Sweep 2: 200 random 2x2 games x 4 affine transforms ==")
    for C, s in [(0.0, 1.0), (1e9 - 1, 1.0), (1e9 - 1e-5, 1e-6), (1e9 - 1e-6, 1e-7)]:
        sub = [a for a in trials if a['offset'] == C and a['scale'] == s]
        bad = [a for a in sub if not a['certificate_valid']]
        print(f"C={C:.6g} s={s:.0e}: n={len(sub)} certificate violations={len(bad)} "
              f"max policy_err={max(a['policy_error_vs_decimal'] for a in sub):.3e} "
              f"max lower-v={max(a['lower_minus_exact'] for a in sub):.3e}")

    # --- Sweep 3: larger games, exact bound recomputation from policies ---
    large = []
    for n in (4, 8, 16):
        for t in range(30):
            g = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
            for C, sc in [(0.0, 1.0), (1e9 - 1e-5, 1e-6)]:
                m = [[C + v * sc for v in r] for r in g]
                out = regret(dict(payoffs=m, steps=1000))
                F = [[Fraction(v) for v in r] for r in m]
                p = [Fraction(v) for v in out['row_policy']]
                q = [Fraction(v) for v in out['column_policy']]
                true_lower = min(sum(F[i][j] * p[i] for i in range(n)) for j in range(n))
                true_upper = max(sum(F[i][j] * q[j] for j in range(n)) for i in range(n))
                large.append(dict(n=n, trial=t, offset=C, scale=sc,
                    lower_overstated=float(Fraction(out['lower_value']) - true_lower),
                    upper_understated=float(true_upper - Fraction(out['upper_value'])),
                    duality_gap=out['duality_gap'],
                    true_gap=float(true_upper - true_lower)))
    results['large_games'] = large
    print("\n== Sweep 3: 4x4/8x8/16x16, reported bounds vs exact bounds of returned policies ==")
    for C, sc in [(0.0, 1.0), (1e9 - 1e-5, 1e-6)]:
        sub = [a for a in large if a['offset'] == C]
        print(f"C={C:.6g} s={sc:.0e}: n={len(sub)} lower overstated>0 in "
              f"{sum(a['lower_overstated']>0 for a in sub)}, upper understated>0 in "
              f"{sum(a['upper_understated']>0 for a in sub)}, "
              f"max overstate={max(a['lower_overstated'] for a in sub):.3e}, "
              f"max understate={max(a['upper_understated'] for a in sub):.3e}")

    # --- Minimal reproducer + prototype fix ------------------------------
    m = [[1000000000.0, 999999999.999997], [999999999.999997, 999999999.999998]]
    a = audit(m); results['minimal'] = a
    fixed = centered_fix(m, 1000)
    v = exact_value_2x2(m)
    results['minimal_fix'] = dict(
        row_policy=fixed['row_policy'], lower_value=fixed['lower_value'],
        upper_value=fixed['upper_value'], duality_gap=fixed['duality_gap'],
        lower_minus_exact=float(Fraction(fixed['lower_value']) - v),
        upper_minus_exact=float(Fraction(fixed['upper_value']) - v),
        certificate_valid=bool(Fraction(fixed['lower_value']) <= v <= Fraction(fixed['upper_value'])))
    print("\n== Minimal reproducer ==")
    print("matrix", m)
    print("engine ", {k: a[k] for k in ('row_policy','lower_value','upper_value','duality_gap','exact_value','lower_minus_exact','certificate_valid')})
    print("fix    ", results['minimal_fix'])

    # --- Prototype fix validated on the random trials --------------------
    fixval = {}
    for C, sc in [(1e9 - 1e-5, 1e-6), (1e9 - 1e-6, 1e-7)]:
        sub = [a for a in trials if a['offset'] == C and a['scale'] == sc]
        bad = 0
        for a in sub:
            f = centered_fix(a['matrix'], 1000); v = exact_value_2x2(a['matrix'])
            if not (Fraction(f['lower_value']) <= v <= Fraction(f['upper_value'])): bad += 1
        fixval[f'C={C} s={sc}'] = dict(fix_violations=bad, engine_violations=sum(not a['certificate_valid'] for a in sub), n=len(sub))
        print(f"fix validation C={C} s={sc}: violations {bad}/{len(sub)} (engine {fixval[f'C={C} s={sc}']['engine_violations']})")
    results['fix_validation'] = fixval

    Path(__file__).with_name('results.json').write_text(json.dumps(results, indent=1))
    print("\nwrote results.json")

if __name__ == '__main__':
    main()
