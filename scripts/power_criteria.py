import numpy as np
rng = np.random.default_rng(1)
def boot_lo(x,B=2000):
    idx=rng.integers(0,len(x),(B,len(x))); return np.percentile(x[idx].mean(1),2.5)
def trial(p1,p16,scenes,runs=9,sd=0.8):
    shared=rng.normal(0,sd,scenes)
    def draw(p):
        lg=np.log(p/(1-p))+shared; return rng.binomial(runs,1/(1+np.exp(-lg)))/runs
    r1,r16=draw(p1),draw(p16); d=r1-r16
    return boot_lo(d)>0, r16.mean()/max(r1.mean(),1e-9)
def run(p1,p16,scenes,sims=800):
    ci=0; ci_and_67=0; ci_and_50=0
    for _ in range(sims):
        sig,ratio=trial(p1,p16,scenes)
        ci+=sig; ci_and_67+=(sig and ratio<=0.67); ci_and_50+=(sig and ratio<=0.5)
    return ci/sims, ci_and_67/sims, ci_and_50/sims
print("H1 power under three criteria  [CI>0 only | CI>0 & ratio<=0.67 | CI>0 & ratio<=0.5]")
for p1,p16 in ((0.8,0.4),(0.8,0.6),(0.7,0.5),(0.6,0.3)):
    for sc in (12,):
        a,b,c=run(p1,p16,sc)
        print(f"  true {p1:.1f}->{p16:.1f}, {sc} scenes:  {a:.2f} | {b:.2f} | {c:.2f}")
print("Sensitivity to between-scene spread (true 0.8->0.5, 12 scenes, CI>0 only)")
for sd in (0.4,0.8,1.5):
    sims=600; ok=0
    for _ in range(sims):
        shared=rng.normal(0,sd,12)
        def draw(p):
            lg=np.log(p/(1-p))+shared; return rng.binomial(9,1/(1+np.exp(-lg)))/9
        ok+= boot_lo(draw(0.8)-draw(0.5))>0
    print(f"  scene sd={sd}: power={ok/sims:.2f}")
