import importlib.util, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
spec=importlib.util.spec_from_file_location("rg","/home/claude/g13/runguard_model.py"); rg=importlib.util.module_from_spec(spec); spec.loader.exec_module(rg)
o=pd.read_pickle("fb/o.pkl"); tr=pd.read_pickle("fb/tr.pkl"); te=pd.read_pickle("fb/te.pkl")
F=['floating','pellet_mm','crumble','n_ingredients','fam_F01','fam_F02','fam_F03','fam_F04','fam_F05','fam_F06','log_mass','month','gap_num']
n=len(te); k=int(round(.2*n)); T=te.rework_t.sum()
for d in (tr,te): d["smallpel"]=((d.pellet_mm<=1.5)|(d.crumble==1)).astype(int)
g=tr.groupby("item_id").high.agg(["sum","count"]); prior=tr.high.mean(); K=5
te["phist"]=te.item_id.map((g["sum"]+K*prior)/(g["count"]+K)).fillna(prior)
tr=tr.copy(); tr["phist"]=np.nan
from sklearn.model_selection import KFold
for a,b in KFold(5,shuffle=True,random_state=0).split(tr):
    gg=tr.iloc[a].groupby("item_id").high.agg(["sum","count"]); tr.iloc[b,tr.columns.get_loc("phist")]=tr.iloc[b].item_id.map((gg["sum"]+K*prior)/(gg["count"]+K)).fillna(prior).values
def lr(cols): return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(tr[cols].fillna(-1),tr.high).predict_proba(te[cols].fillna(-1))[:,1]
S={
 "Rule A: smallest 20% of orders": -te.tonnes.values,
 "Rule B: small pellet or crumble first, then smallest": te.smallpel.values*1000 - te.tonnes.values,
 "Rule C: product's 2025 rework rate, then smallest": te["phist"].values*1000 - te.tonnes.values/1000,
 "Simple model D: logistic on pellet type + order size": lr(["pellet_mm","crumble","floating","log_mass"]),
 "Simple model E: logistic on product history + order size": lr(["phist","log_mass"]),
 "RunGuard (random forest, 13 features)": te.ph.values,
}
rows=[]
for name,s in S.items():
    top=np.argsort(-s)[:k]; topt=np.argsort(-(s if name.startswith("RunGuard") or "model" in name else s))[:k]
    sc=te.ph.values*te.tonnes.values if name.startswith("RunGuard") else (s*te.tonnes.values if "model" in name else s)
    tt=np.argsort(-sc)[:k]
    rows.append([name, roc_auc_score(te.high,s), te.high.values[top].mean(), te.high.values[top].sum()/te.high.sum(), te.blow.values[top].sum(), te.rework_t.values[tt].sum()/T])
R=pd.DataFrame(rows,columns=["approach","AUC","precision_top20","recall_top20","blowouts_top20","tonnes_top20"])
pd.set_option("display.width",200); print(R.round(3).to_string(index=False))
best=R.iloc[:-1].sort_values("AUC").iloc[-1].approach; sb=S[best]; rng=np.random.default_rng(0); d=[];dp=[]
y=te.high.values
for _ in range(2000):
    i=rng.integers(0,n,n)
    if y[i].min()==y[i].max(): continue
    d.append(roc_auc_score(y[i],te.ph.values[i])-roc_auc_score(y[i],sb[i]))
print("\nbest simple:",best,"| AUC gain of RunGuard 95% CI",np.percentile(d,[2.5,50,97.5]).round(3))
pr=[]
for _ in range(2000):
    i=rng.integers(0,n,n); a=np.argsort(-te.ph.values[i])[:k]; b=np.argsort(-sb[i])[:k]; pr.append(y[i][a].mean()-y[i][b].mean())
print("precision gain at top 20% 95% CI",np.percentile(pr,[2.5,50,97.5]).round(3))
rgH=set(np.argsort(-te.ph.values)[:k]); ruH=set(np.argsort(-sb)[:k])
only_rg=list(rgH-ruH); only_ru=list(ruH-rgH); both=list(rgH&ruH)
print(f"\nflag overlap with best simple: both {len(both)} ({y[both].mean():.1%} >5%), RunGuard only {len(only_rg)} ({y[only_rg].mean():.1%}), simple only {len(only_ru)} ({y[only_ru].mean():.1%})")
te["sizeband"]=pd.cut(te.tonnes,[0,10,20,30,1e9],labels=["<10","10-20","20-30","30+"])
print("\nAUC within size band x pellet type (cells with >=10 positives):")
for (sb_,sp),dd in te.groupby(["sizeband","smallpel"]):
    if dd.high.sum()>=10 and dd.high.sum()<len(dd): print(f"  size {sb_}, small pellet/crumble={sp}: n={len(dd)}, pos={dd.high.sum()}, AUC {roc_auc_score(dd.high,dd.ph):.2f}")
aucs=[];w=[]
for it,dd in te.groupby("item_id"):
    if 0<dd.high.sum()<len(dd): aucs.append(roc_auc_score(dd.high,dd.ph)); w.append(len(dd))
print(f"within-product AUC (weighted mean over {len(aucs)} products with mixed outcomes): {np.average(aucs,weights=w):.2f}")
print("\n== Unseen products ==")
new=~te.item_id.isin(tr.item_id); dn=te[new]
print(f"chronological test: {new.sum()} orders ({new.mean():.1%}) of {dn.item_id.nunique()} products never seen in 2025; {dn.high.sum()} above 5%")
if dn.high.nunique()>1: print("  RunGuard AUC on them:",round(roc_auc_score(dn.high,dn.ph),2),"| precision of those placed in High:",round(dn[dn.tier=='High'].high.mean(),2),"n",(dn.tier=='High').sum())
X=rg.prep(o[F]); y_all=o.high.values; grp=o.item_id.values; P=np.zeros(len(o)); PL=np.zeros(len(o))
from sklearn.ensemble import RandomForestClassifier
for a,b in GroupKFold(5).split(X,y_all,grp):
    P[b]=np.mean([RandomForestClassifier(500,min_samples_leaf=20,n_jobs=-1,random_state=s).fit(X.iloc[a],y_all[a]).predict_proba(X.iloc[b])[:,1] for s in range(3)],0)
    PL[b]=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)).fit(X.iloc[a][["pellet_mm","crumble","floating","log_mass"]],y_all[a]).predict_proba(X.iloc[b][["pellet_mm","crumble","floating","log_mass"]])[:,1]
kk=int(.2*len(o))
print(f"leave-products-out (5 folds, {o.item_id.nunique()} products, {len(o)} orders): RunGuard AUC {roc_auc_score(y_all,P):.3f}, precision top20 {y_all[np.argsort(-P)[:kk]].mean():.1%} | simple model D AUC {roc_auc_score(y_all,PL):.3f}, precision {y_all[np.argsort(-PL)[:kk]].mean():.1%}")
R.to_csv("fb/rules.csv",index=False)
