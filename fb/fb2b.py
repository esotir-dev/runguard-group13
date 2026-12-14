import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
te=pd.read_pickle("fb/te.pkl"); tr=pd.read_pickle("fb/tr.pkl")
n=len(te); k=int(round(.2*n)); y=te.high.values; R=te.rework_t.values; t=te.tonnes.values
sp=((te.pellet_mm<=1.5)|(te.crumble==1)).astype(int).values
ruleB=sp*1000-t
g=tr.groupby("item_id").high.agg(["sum","count"]); prior=tr.high.mean()
ph_hist=te.item_id.map((g["sum"]+5*prior)/(g["count"]+5)).fillna(prior).values
ruleC=ph_hist*1000-t/1000
rg_t=te.ph.values*t
rng=np.random.default_rng(1)
def cap(s,i): top=np.argsort(-s[i])[:k]; return R[i][top].sum()/R[i].sum()
for nm,s in [("Rule B",ruleB),("Rule C",ruleC)]:
    d=[cap(rg_t,i)-cap(s,i) for i in (rng.integers(0,n,n) for _ in range(2000))]
    print(f"tonnes capture RunGuard {cap(rg_t,np.arange(n)):.3f} vs {nm} {cap(s,np.arange(n)):.3f}: diff 95% CI",np.percentile(d,[2.5,50,97.5]).round(3))
a_rg=[];a_sz=[];w=[]
for it,dd in te.groupby("item_id"):
    if 0<dd.high.sum()<len(dd):
        a_rg.append(roc_auc_score(dd.high,dd.ph)); a_sz.append(roc_auc_score(dd.high,-dd.tonnes)); w.append(len(dd))
print(f"within-product AUC: RunGuard {np.average(a_rg,weights=w):.3f} vs order size alone {np.average(a_sz,weights=w):.3f} ({len(w)} products)")
new=~te.item_id.isin(tr.item_id).values
print("unseen products, Rule B AUC",round(roc_auc_score(y[new],ruleB[new]),2),"| RunGuard",round(roc_auc_score(y[new],te.ph.values[new]),2))
print("blowouts in High tier: RunGuard",te.blow.values[np.argsort(-te.ph.values)[:k]].sum(),"Rule B",te.blow.values[np.argsort(-ruleB)[:k]].sum())
print("small pellet/crumble orders in test:",sp.sum(),"| size cutoff that fills to 20%:",round(np.sort(t[sp==0])[k-sp.sum()-1],1),"t")
