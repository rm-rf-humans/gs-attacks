import numpy as np
from scipy.stats import binom
rng = np.random.default_rng(0)

print("A. Bit-match threshold for per-view FPR (null = Bernoulli(1/2) bits)")
for L in (32, 48):
    for fpr in (1e-2, 1e-3, 1e-4):
        tau = int(binom.isf(fpr, L, 0.5)) + 1
        print(f"  L={L:2d} FPR<={fpr:.0e}: need >= {tau}/{L} bits ({tau/L:.3f} bit acc)  exact FPR={binom.sf(tau-1,L,.5):.2e}")

print("\nB. Null renders needed to estimate FPR=1e-3 (rule of three / relative error)")
for n in (1e3, 1e4, 1e5):
    se = np.sqrt(1e-3*(1-1e-3)/n)
    print(f"  n={int(n):>6}: expected false alarms={n*1e-3:6.1f}, 95% rel. half-width ~ {1.96*se/1e-3:5.0%}")

def boot_ci(x, B=2000):
    n = len(x); idx = rng.integers(0, n, (B, n))
    m = x[idx].mean(1); return np.percentile(m, [2.5, 97.5])

def scene_rsr(p, n_scenes, runs, sd):
    logit = np.log(p/(1-p)) + rng.normal(0, sd, n_scenes)
    pt = 1/(1+np.exp(-logit))
    return rng.binomial(runs, pt)/runs

def power_h1(p1, p16, scenes=12, runs=9, sd=0.8, sims=800):
    ok = 0
    for _ in range(sims):
        shared = rng.normal(0, sd, scenes)
        def draw(p):
            lg = np.log(p/(1-p)) + shared
            return rng.binomial(runs, 1/(1+np.exp(-lg)))/runs
        r1, r16 = draw(p1), draw(p16)
        d = r1 - r16
        lo, hi = boot_ci(d)
        ok += (lo > 0) and (r16.mean() <= 0.5*r1.mean())
    return ok/sims

def power_h2(delta, scenes=12, runs=9, sd=0.8, sims=800, base=0.5):
    ok = 0
    for _ in range(sims):
        shared = rng.normal(0, sd, scenes)
        def d23(p2, p3):
            def draw(p):
                lg = np.log(p/(1-p)) + shared
                return rng.binomial(runs, 1/(1+np.exp(-lg)))/runs
            return draw(p3) - draw(p2)
        priv = d23(0.15, min(0.15+base+delta/2, 0.97))
        red  = d23(0.15, min(0.15+base-delta/2+0.0, 0.97))
        diff = priv - red
        lo, hi = boot_ci(diff)
        ok += (lo > 0) and (diff.mean() >= 0.3)
    return ok/sims

print("\nC1. Power for H1 (RSR drops by half from n=1 to n=16), 12 scenes x 9 runs/scene")
for p1, p16 in ((0.8, 0.4), (0.8, 0.5), (0.6, 0.3), (0.9, 0.3)):
    print(f"  true RSR n=1:{p1:.1f} -> n=16:{p16:.1f}   power={power_h1(p1,p16):.2f}")

print("\nC2. Power vs number of scenes for H1 (true 0.8 -> 0.4)")
for sc in (6, 12, 24):
    print(f"  scenes={sc:2d}  power={power_h1(0.8,0.4,scenes=sc):.2f}")

print("\nC3. Power for H2 (Delta23 gap threshold 0.3), 12 scenes x 9 runs")
for gap in (0.3, 0.4, 0.5):
    print(f"  true gap in Delta23={gap:.1f}  power={power_h2(gap):.2f}")
print("\nC4. H2 power vs scenes (true gap 0.4)")
for sc in (6, 12, 24):
    print(f"  scenes={sc:2d}  power={power_h2(0.4,scenes=sc):.2f}")
