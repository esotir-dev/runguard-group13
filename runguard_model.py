import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

EXCLUDED_PRODUCT = "XGRQ6PPHVFP6HYD4OIID"
MIN_ORDERS = 5
HIGH, BLOW = 0.05, 0.25
SEEDS = [0, 1, 2, 3, 4]
RF = dict(n_estimators=500, min_samples_leaf=20, n_jobs=-1)

def find(folder, pattern):
    hits = sorted(glob.glob(os.path.join(folder, pattern)))
    if not hits:
        raise FileNotFoundError(f"No file matching {pattern} in {folder}")
    return hits[0]

def build_orders(folder):
    mat = pd.read_csv(find(folder, "*manufacturing_materials.csv")).drop_duplicates()
    rew = pd.read_csv(find(folder, "*rework.csv")).drop_duplicates()
    props = pd.read_csv(find(folder, "*item_properties.csv"))
    fam = pd.read_csv(find(folder, "family_map.csv"))[["component_id", "family"]]

    mat["date"] = pd.to_datetime(mat["date"]).dt.normalize()

    orders = mat.groupby("manufacturing_order_id").agg(
        item_id=("item_id", "first"),
        date=("date", "min"),
        tonnes=("quantity", lambda q: q.sum() / 1000),
        n_ingredients=("component_id", "nunique"),
    )

    days = orders[["item_id", "date"]].drop_duplicates().sort_values(["item_id", "date"])
    days["gap_num"] = days.groupby("item_id")["date"].diff().dt.days.fillna(-1)
    orders = orders.join(days.set_index(["item_id", "date"]), on=["item_id", "date"])

    rate = rew.groupby("manufacturing_order_id")["rework_rate"].mean()
    orders = orders.join(rate, how="inner")
    orders["rework_t"] = orders["rework_rate"] * orders["tonnes"]

    orders = orders[orders["item_id"] != EXCLUDED_PRODUCT]
    counts = orders["item_id"].value_counts()
    orders = orders[orders["item_id"].isin(counts[counts >= MIN_ORDERS].index)].copy()

    props = props.set_index("item_id")
    orders["floating"] = (orders["item_id"].map(props["pellet_type"]) == "floating").astype(int)
    code = orders["item_id"].map(props["pellet_size"]).astype(str)
    mm = code.str.extract(r"^(\d\d)[SF]$")[0].astype(float) / 10
    orders["pellet_mm"] = mm
    orders["crumble"] = (code == "C0S").astype(int)

    m = mat.merge(fam, on="component_id", how="left")
    m = m[m["family"].fillna("").str.match(r"^F\d\d$")]
    fam_mass = m.pivot_table(index="manufacturing_order_id", columns="family",
                             values="quantity", aggfunc="sum", fill_value=0)
    total = mat.groupby("manufacturing_order_id")["quantity"].sum()
    shares = fam_mass.div(total, axis=0).reindex(orders.index).fillna(0)
    keep = [f for f in shares.columns if shares[f].mean() > 0.02]
    for f in keep:
        orders[f"fam_{f}"] = shares[f]

    orders["log_mass"] = np.log(orders["tonnes"])
    orders["month"] = orders["date"].dt.month

    orders["high"] = (orders["rework_rate"] > HIGH).astype(int)
    orders["blow"] = (orders["rework_rate"] > BLOW).astype(int)

    features = (["floating", "pellet_mm", "crumble", "n_ingredients"]
                + [f"fam_{f}" for f in keep]
                + ["log_mass", "month", "gap_num"])
    return orders.sort_values("date"), features

def prep(X):
    return X.fillna(-1)

def fit_ensemble(X, y):
    return [RandomForestClassifier(random_state=s, **RF).fit(prep(X), y) for s in SEEDS]

def predict(models, X):
    return np.mean([m.predict_proba(prep(X))[:, 1] for m in models], axis=0)

def permutation_auc_drop(models, X, y, n_repeats=10, seed=0):
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, predict(models, X))
    out = {}
    for col in X.columns:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].values)
            drops.append(base - roc_auc_score(y, predict(models, Xp)))
        out[col] = np.mean(drops)
    return pd.Series(out).sort_values(ascending=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_folder")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    orders, feats = build_orders(args.data_folder)
    train = orders[orders["date"].dt.year == 2025]
    test = orders[(orders["date"] >= "2026-01-01") & (orders["date"] <= "2026-06-30")].copy()
    print(f"Orders: {len(orders)} | train 2025: {len(train)} | test Jan-Jun 2026: {len(test)}")
    print(f"Features ({len(feats)}): {feats}\n")

    Xtr, Xte = train[feats], test[feats]
    m_high = fit_ensemble(Xtr, train["high"])
    m_blow = fit_ensemble(Xtr, train["blow"])

    test["p_high_rework"] = predict(m_high, Xte)
    test["p_blowout"] = predict(m_blow, Xte)
    test["risk_weighted_t"] = test["p_high_rework"] * test["tonnes"]

    auc_high = roc_auc_score(test["high"], test["p_high_rework"])
    auc_blow = roc_auc_score(test["blow"], test["p_blowout"])
    top = test.nlargest(int(round(0.2 * len(test))), "risk_weighted_t")
    caught = top["rework_t"].sum() / test["rework_t"].sum()
    print(f"AUC high rework (>5%):  {auc_high:.3f}")
    print(f"AUC blowout (>25%):     {auc_blow:.3f}  ({test['blow'].sum()} blowouts in test)")
    print(f"Top 20% by risk-weighted tonnes catch {caught:.0%} of 2026 rework tonnes\n")

    rank = test["p_high_rework"].rank(ascending=False, method="first") / len(test)
    test["risk_tier"] = np.select([rank <= 0.2, rank <= 0.5], ["High", "Medium"], "Low")
    tiers = test.groupby("risk_tier").agg(
        orders=("high", "size"),
        pct_above_5=("high", "mean"),
        blowouts=("blow", "sum"),
        rework_t=("rework_t", "sum"),
    ).reindex(["High", "Medium", "Low"])
    tiers["share_rework_t"] = tiers["rework_t"] / tiers["rework_t"].sum()
    print("Risk tiers:")
    print(tiers.assign(pct_above_5=lambda d: (100 * d.pct_above_5).round(1),
                       share_rework_t=lambda d: (100 * d.share_rework_t).round(1),
                       rework_t=lambda d: d.rework_t.round(1)).to_string(), "\n")

    imp = permutation_auc_drop(m_high, Xte, test["high"])
    print("Permutation importance (drop in AUC when shuffled):")
    print(imp.round(4).to_string())

    cols = ["item_id", "date", "tonnes", "rework_rate", "p_high_rework",
            "p_blowout", "risk_weighted_t", "risk_tier"]
    out = test.reset_index()[["manufacturing_order_id"] + cols].rename(
        columns={"rework_rate": "actual_rework_rate"})
    out["date"] = out["date"].dt.date
    out = out.round({"tonnes": 2, "actual_rework_rate": 4, "p_high_rework": 3,
                     "p_blowout": 4, "risk_weighted_t": 2})
    out.to_csv(os.path.join(args.out, "runguard_predictions_2026.csv"), index=False)
    tiers.to_csv(os.path.join(args.out, "runguard_tiers_2026.csv"))
    imp.rename("auc_drop").to_csv(os.path.join(args.out, "runguard_importance.csv"))
    print(f"\nSaved predictions, tiers and importance to {args.out}")

if __name__ == "__main__":
    main()
