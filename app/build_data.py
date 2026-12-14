import importlib.util, json, numpy as np, pandas as pd, shap, warnings
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

spec = importlib.util.spec_from_file_location("rg", "/home/claude/g13/runguard_model.py")
rg = importlib.util.module_from_spec(spec); spec.loader.exec_module(rg)
orders, F = rg.build_orders("/home/claude/g13/data")
train = orders[orders.date.dt.year == 2025]
test = orders[(orders.date >= "2026-01-01") & (orders.date <= "2026-06-30")].copy()
Xtr, Xte = train[F], test[F]

m_high = rg.fit_ensemble(Xtr, train["high"])
m_blow = rg.fit_ensemble(Xtr, train["blow"])
test["p_high"] = rg.predict(m_high, Xte)
test["p_blow"] = rg.predict(m_blow, Xte)
test["rwt"] = test.p_high * test.tonnes

auc_h = roc_auc_score(test.high, test.p_high); auc_b = roc_auc_score(test.blow, test.p_blow)
k = int(round(0.2 * len(test)))
cap = test.nlargest(k, "rwt").rework_t.sum() / test.rework_t.sum()
perfect = test.nlargest(k, "rework_t").rework_t.sum() / test.rework_t.sum()
rank = test.p_high.rank(ascending=False, method="first") / len(test)
test["tier"] = np.select([rank <= .2, rank <= .5], ["High", "Medium"], "Low")
tiers = test.groupby("tier").agg(n=("high", "size"), hit=("high", "mean"), blows=("blow", "sum"), t=("rework_t", "sum"))
tiers["share_t"] = tiers.t / tiers.t.sum()
print(f"AUC {auc_h:.3f} / {auc_b:.3f} | top20 {cap:.3f} | perfect {perfect:.3f}")
print(tiers.round(3))
assert round(auc_h, 2) == 0.79 and round(auc_b, 2) == 0.74
print("exact", cap, tiers.hit.to_dict(), test[test.tier=="High"].high.sum())

brank = test.p_blow.rank(ascending=False, method="first"); test["bflag"] = brank <= int(0.10 * len(test)); thr = test[test.bflag].p_blow.min()
bf = test[test.bflag]
print(f"Blowout flag: {len(bf)} orders ({bf.blow.sum()} of {test.blow.sum()} blowouts), threshold {thr:.3f}")

Xs = rg.prep(Xte)
S = np.zeros((len(Xs), len(F))); base = 0.0
for m in m_high:
    ex = shap.TreeExplainer(m)
    sv = ex.shap_values(Xs, check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else sv[..., 1]
    S += sv / len(m_high); base += np.atleast_1d(ex.expected_value)[-1] / len(m_high)
err = np.abs(base + S.sum(1) - test.p_high.values).max()
print("SHAP additivity max error", round(err, 5), "| base", round(base, 3))
mean_abs = pd.Series(np.abs(S).mean(0), index=F).sort_values(ascending=False)
print(mean_abs.round(4))

med = train[F].median()
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
def reason(f, r):
    v = r[f]
    if f == "log_mass":
        if r.tonnes < np.exp(med["log_mass"]):
            return f"Small order ({r.tonnes:.1f} t): every order loses a similar fixed amount, so small orders have higher rework rates", "size"
        return f"Order size {r.tonnes:.1f} t", "size"
    if f == "pellet_mm":
        if r.crumble == 1: return "Crumble product", "product"
        return (f"Pellet size {v:.1f} mm" + (" (small pellet)" if v <= 1.5 else "")) if not np.isnan(v) else "Non-standard pellet size", "product"
    if f == "crumble":
        return ("Crumble product" if v == 1 else "Not a crumble"), "product"
    if f == "floating":
        return ("Floating feed" if v == 1 else "Sinking feed"), "product"
    if f == "n_ingredients":
        return f"Recipe with {int(v)} ingredients ({'more' if v > med[f] else 'fewer'} than usual)", "recipe"
    if f.startswith("fam_"):
        fam = f[4:]
        return (f"Recipe heavy in ingredient family {fam} ({v:.0%} of the order)" if v > med[f]
                else f"Little ingredient family {fam} in the recipe ({v:.0%} of the order)"), ("recipe:" + fam if v > med[f] else "recipe")
    if f == "gap_num":
        if v < 0: return "First time this product appears in the data", "gap"
        if v >= 60: return f"Product not made for 60+ days ({int(v)} days)", "gap"
        if v <= 1: return "Same product also made the day before", "gap_short"
        return f"{int(v)} days since this product was last made", "gap"
    if f == "month":
        return f"Month: {MON[int(v) - 1]}", "season"
    return f, "other"

ACT = {
    "size": "Combine with another order of the same product, or plan it next to a similar recipe.",
    "product": "Extra quality check at start-up, or plan it on an experienced shift.",
    "recipe": "Check the incoming ingredient lots of family {fam} before the run.",
    "recipe_n": "Check the recipe and the incoming ingredient lots before the run.",
    "gap": "Check the start-up settings against the last good run of this product.",
    "gap_short": "Plan it as one continuous run with the previous day's order where possible.",
    "season": "No specific action: the winter effect is small.",
}
MIN_C = 0.005
runs = []
for i, (oid, r) in enumerate(test.iterrows()):
    c = S[i]; idx = [j for j in np.argsort(-c) if c[j] > MIN_C][:3]
    rs = [];  groups = []
    for j in idx:
        txt, g = reason(F[j], r); rs.append({"t": txt, "c": round(float(c[j]) * 100, 1)}); groups.append(g)
    if r.tier == "Low":
        akey, act = "none", "No action needed."
    elif r.bflag:
        akey, act = "blow", "Highest priority: consider moving or splitting the order."
    elif groups:
        g = groups[0]
        if g.startswith("recipe:"): akey, act = "recipe", ACT["recipe"].format(fam=g.split(":")[1])
        elif g == "recipe": akey, act = "recipe", ACT["recipe_n"]
        else: akey, act = g, ACT.get(g, "Review before the run.")
    else:
        akey, act = "watch", "Watch the start-up; no single strong driver."
    runs.append({"id": oid[:8], "p": r.item_id[:6], "d": r.date.strftime("%Y-%m-%d"), "t": round(r.tonnes, 1),
                 "ps": str(rg_props.loc[r.item_id, "pellet_size"]) if False else None,
                 "tier": r.tier, "ph": round(float(r.p_high), 3), "pb": round(float(r.p_blow), 3), "bf": bool(r.bflag),
                 "rwt": round(float(r.rwt), 2), "act_rate": round(float(r.rework_rate), 4),
                 "reasons": rs, "akey": akey, "action": act})

props = pd.read_csv(rg.find("/home/claude/g13/data", "*item_properties.csv")).set_index("item_id")
for run, (oid, r) in zip(runs, test.iterrows()):
    run["ps"] = str(props.loc[r.item_id, "pellet_size"]); run["ty"] = str(props.loc[r.item_id, "pellet_type"])

mon = test.groupby([test.date.dt.month, "tier"]).high.mean().unstack()[["High", "Medium", "Low"]]
monthly = [{"m": MON[m - 1], "High": round(float(row.High), 3), "Medium": round(float(row.Medium), 3), "Low": round(float(row.Low), 3)} for m, row in mon.iterrows()]

test["wk"] = test.date.dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")
for run, w in zip(runs, test.wk): run["wk"] = w
wk = test.groupby("wk").agg(n=("tier", "size"), nh=("tier", lambda s: (s == "High").sum()), nb=("bflag", "sum"), b=("blow", "sum"))
demo = "2026-02-23"
print("demo week", demo, wk.loc[demo].to_dict())

data = {
    "agreed": {"auc_high": 0.79, "auc_blow": 0.74, "top20": 0.38, "perfect": round(float(perfect), 2),
               "tiers": {"High": 0.38, "Medium": 0.14, "Low": 0.04}, "unexplained": 0.80},
    "tiers": {t: {"n": int(tiers.loc[t, "n"]), "hit": round(float(tiers.loc[t, "hit"]), 3), "blows": int(tiers.loc[t, "blows"]),
                  "share_t": round(float(tiers.loc[t, "share_t"]), 3)} for t in ["High", "Medium", "Low"]},
    "bflag": {"n": int(len(bf)), "caught": int(bf.blow.sum()), "total": int(test.blow.sum()), "rate": round(float(bf.blow.mean()), 3), "base": round(float(test.blow.mean()), 3)},
    "n_test": int(len(test)), "n_train": int(len(train)),
    "shap_global": [{"f": f, "v": round(float(v) * 100, 2)} for f, v in mean_abs.items()],
    "models": [["Gradient boosting (sklearn)", 0.751], ["Extra trees", 0.770], ["Logistic regression", 0.773],
               ["Gradient boosting, simpler", 0.773], ["CatBoost + product ID", 0.773], ["CatBoost", 0.774],
               ["LightGBM", 0.781], ["XGBoost", 0.784], ["Random forest (RunGuard)", 0.788]],
    "monthly": monthly, "weeks": list(wk.index), "demo_week": demo, "runs": runs,
}
json.dump(data, open("/home/claude/g13/app/rg_data.json", "w"), separators=(",", ":"))
print("orders", len(runs), "| json KB", round(len(json.dumps(data, separators=(",", ":"))) / 1024))
ex = [r for r in runs if r["wk"] == demo and r["tier"] == "High"][:3]
for r in ex: print(r["p"], r["t"], r["tier"], r["bf"], r["reasons"], r["action"])
