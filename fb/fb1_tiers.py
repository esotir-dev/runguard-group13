import importlib.util, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from statsmodels.stats.proportion import proportion_confint as ci
spec=importlib.util.spec_from_file_location("rg","/home/claude/g13/runguard_model.py"); rg=importlib.util.module_from_spec(spec); spec.loader.exec_module(rg)
o,F=rg.build_orders("/home/claude/g13/data")
tr=o[o.date.dt.year==2025]; te=o[(o.date>="2026-01-01")&(o.date<="2026-06-30")].copy()
mh=rg.fit_ensemble(tr[F],tr.high); mb=rg.fit_ensemble(tr[F],tr.blow)
te["ph"]=rg.predict(mh,te[F]); te["pb"]=rg.predict(mb,te[F]); te["rwt"]=te.ph*te.tonnes
n=len(te); print("test orders",n,"| high-rework base rate",round(te.high.mean(),4),te.high.sum(),"| blowouts",te.blow.sum(),round(te.blow.mean(),4))
print("weeks",te.date.dt.to_period("W").nunique(),"orders/week",round(n/te.date.dt.to_period("W").nunique(),1))
rk=te.ph.rank(ascending=False,method="first")/n
te["tier"]=np.select([rk<=.2,rk<=.5],["High","Medium"],"Low")
T=te.rework_t.sum()
print("\n== Tiers ==")
for t in ["High","Medium","Low"]:
    d=te[te.tier==t]; lo,hi=ci(d.high.sum(),len(d),method="wilson")
    print(f"{t:6s} n={len(d)} share={len(d)/n:.0%} | >5%: {d.high.sum()} = {d.high.mean():.1%} (95% CI {lo:.1%}-{hi:.1%}) | blowouts {d.blow.sum()} | mean rate {d.rework_rate.mean():.2%} | rework t {d.rework_t.sum():.1f} = {d.rework_t.sum()/T:.1%} | median size {d.tonnes.median():.1f} t | score range {d.ph.min():.3f}-{d.ph.max():.3f}")
print("share of all high-rework orders caught by High:",round(te[te.tier=="High"].high.sum()/te.high.sum(),3),"| High+Medium:",round(te[te.tier!="Low"].high.sum()/te.high.sum(),3))
print("\n== Cutoff sensitivity for the High tier (top k% by risk score) ==")
print("k   orders  per_wk  precision  recall(>5%)  lift  blowouts  tonnes_share")
W=te.date.dt.to_period("W").nunique()
for k in [.05,.10,.15,.20,.25,.30,.40,.50]:
    s=te[rk<=k]; print(f"{k:.0%} {len(s):6d} {len(s)/W:7.1f} {s.high.mean():9.1%} {s.high.sum()/te.high.sum():11.1%} {s.high.mean()/te.high.mean():5.1f} {s.blow.sum():8d} {s.rework_t.sum()/T:11.1%}")
print("\n== High orders per week (workload) ==")
wk=te.groupby(te.date.dt.to_period("W")).agg(n=("tier","size"),h=("tier",lambda s:(s=="High").sum()),b=("pb",lambda s:0))
print(wk.h.describe().round(1).to_dict())
print("\n== Fixed thresholds from 2025 (deployment check) ==")
a=tr[tr.date<"2025-09-01"]; v=tr[tr.date>="2025-09-01"]
pv=rg.predict(rg.fit_ensemble(a[F],a.high),v[F]); t80,t50=np.quantile(pv,.8),np.quantile(pv,.5)
print("thresholds from 2025 validation: High >=",round(t80,3),"Medium >=",round(t50,3))
for name,m in [("High",te.ph>=t80),("Medium",(te.ph>=t50)&(te.ph<t80)),("Low",te.ph<t50)]:
    d=te[m]; print(f"  {name}: {len(d)} orders ({len(d)/n:.0%}), {d.high.mean():.1%} above 5%")
print("\n== Blowout flag sensitivity (top k% by blowout score) ==")
rb=te.pb.rank(ascending=False,method="first")/n
for k in [.05,.10,.15,.20]:
    s=te[rb<=k]; print(f"top {k:.0%}: {len(s)} orders ({len(s)/W:.1f}/wk), blowouts {s.blow.sum()}/{te.blow.sum()} ({s.blow.sum()/te.blow.sum():.0%}), rate {s.blow.mean():.1%} vs {te.blow.mean():.1%} (x{s.blow.mean()/te.blow.mean():.1f}), also >5%: {s.high.mean():.1%}")
te["bf"]=rb<=.10
print("\n== Tier x blowout flag ==")
print(pd.crosstab(te.tier,te.bf,margins=True))
print("blowouts by tier among flagged:",te[te.bf].groupby("tier").blow.sum().to_dict())
te.to_pickle("/home/claude/g13/fb/te.pkl"); tr.to_pickle("/home/claude/g13/fb/tr.pkl"); o.to_pickle("/home/claude/g13/fb/o.pkl")
