import json, numpy as np, pandas as pd, statsmodels.formula.api as smf, warnings; warnings.filterwarnings("ignore")
o = pd.read_pickle("fb/o.pkl"); te = pd.read_pickle("fb/te.pkl")
R = pd.DataFrame(json.load(open("app/rg_data.json"))["runs"])
def grp(t):
    if t.startswith(("Small order", "Order size")): return "Order size"
    if t.startswith(("Pellet", "Crumble", "Floating", "Sinking", "Non-standard")): return "Product type"
    if "ingredient family" in t or t.startswith("Recipe with"): return "Recipe make-up"
    if "days" in t or "First time" in t or "day before" in t: return "Time since last made"
    if t.startswith("Month"): return "Month"
    return "Other"
h = R[R.tier == "High"]
print("Top reason among High orders:", (h.reasons.apply(lambda r: grp(r[0]["t"]) if r else "None").value_counts(normalize=True) * 100).round(1).to_dict())
print("Among top-3 reasons of High orders:", {g: round(np.mean([g in {grp(x["t"]) for x in r} for r in h.reasons]), 2) for g in ["Order size", "Product type", "Recipe make-up", "Time since last made", "Month"]})
y = o[o.rework_t > 0].copy(); y["lr"] = np.log(y.rework_t); y["lt"] = np.log(y.tonnes)
fe = smf.ols("lr ~ lt + C(item_id)", y).fit(cov_type="cluster", cov_kwds={"groups": y.item_id.astype("category").cat.codes})
print("within-product elasticity:", round(fe.params["lt"], 3), fe.conf_int().loc["lt"].round(3).tolist())
print("median regression (orders with rework):", smf.quantreg("rework_t ~ tonnes", y).fit(q=.5).params.round(4).to_dict())
hi = te[(te.ph.rank(ascending=False, method="first") <= round(.2 * len(te))) & (te.tonnes < 10)]
def has(r, days): return ((o.item_id == r.item_id) & (o.index != r.name) & ((o.date - r.date).abs() <= pd.Timedelta(days=days))).any()
print("small High orders:", len(hi), "| partner within 7 days:", round(hi.apply(lambda r: has(r, 7), axis=1).mean(), 3), "| within 3 days:", round(hi.apply(lambda r: has(r, 3), axis=1).mean(), 3))
