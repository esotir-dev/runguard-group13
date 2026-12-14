import json, math, sys, time, importlib.util
import numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/g13/fb")
import scheduler as SC

spec = importlib.util.spec_from_file_location("rg", "/home/claude/g13/runguard_model.py")
rg = importlib.util.module_from_spec(spec); spec.loader.exec_module(rg)
tr = pd.read_pickle("/home/claude/g13/fb/tr.pkl"); te = pd.read_pickle("/home/claude/g13/fb/te.pkl")
F = ['floating', 'pellet_mm', 'crumble', 'n_ingredients', 'fam_F01', 'fam_F02', 'fam_F03', 'fam_F04', 'fam_F05', 'fam_F06', 'log_mass', 'month', 'gap_num']
MH = rg.fit_ensemble(tr[F], tr["high"])
TAU = float(te.sort_values("ph", ascending=False).ph.iloc[int(round(.2 * len(te))) - 1])
BASE_T, ADJ_T = float(sys.argv[1]) if len(sys.argv) > 1 else 15, float(sys.argv[2]) if len(sys.argv) > 2 else 3
H = 7 * 1440
BETTER = [None]

def week_orders(monday):
    w = te[(te.date >= monday) & (te.date < monday + pd.Timedelta(days=7))].copy()
    out = []
    for oid, r in w.iterrows():
        day = (r.date - monday).days
        base = dict(item_id=r.item_id, pellet_mm=float(r.pellet_mm), crumble=int(r.crumble), floating=int(r.floating),
                    r=max(0, (day - 2) * 1440), d=min(H, (day + 3) * 1440), ph=float(r.ph), tonnes=float(r.tonnes), oid=oid)
        maxq = max(SC.ASSUMPTIONS["lines"][l]["max_batch_t"] for l in SC.L if SC.eligible(base, l))
        nb = max(1, math.ceil(r.tonnes / maxq - 1e-9))
        for b in range(nb):
            out.append(dict(base, id=oid[:8] + (f"-{b+1}" if nb > 1 else ""), q=r.tonnes / nb, batches=nb))
    return w, out

def rescore_merged(w, a, b):
    ra, rb = w.loc[a], w.loc[b]; qa, qb = ra.tonnes, rb.tonnes
    row = ra[F].copy()
    for c in [c for c in F if c.startswith("fam_")]:
        row[c] = (ra[c] * qa + rb[c] * qb) / (qa + qb)
    row["n_ingredients"] = max(ra.n_ingredients, rb.n_ingredients)
    row["log_mass"] = np.log(qa + qb); row["gap_num"] = ra.gap_num if ra.date <= rb.date else rb.gap_num
    return float(rg.predict(MH, pd.DataFrame([row])[F])[0])

def check(orders, base, flagged_ids, w):
    byid = {o["id"]: o for o in orders}; res = []
    for fid in flagged_ids:
        o = byid[fid]; cands = []
        for p in orders:
            if p["item_id"] == o["item_id"] and p["oid"] != o["oid"] and p["batches"] == 1 and o["batches"] == 1:
                q = o["q"] + p["q"]; rr = max(o["r"], p["r"]); dd = min(o["d"], p["d"])
                merged = dict(o, id=o["id"] + "+" + p["id"], q=q, r=rr, d=dd)
                fits = any(SC.eligible(merged, l) and q <= SC.ASSUMPTIONS["lines"][l]["max_batch_t"] for l in SC.L)
                sol = SC.solve([x for x in orders if x["id"] not in (o["id"], p["id"])] + [merged], ADJ_T, hint=base["plan"]) if (fits and rr < dd) else None
                unk = bool(sol) and sol.get("status") == "unknown"; sol = None if unk else sol
                new_p = rescore_merged(w, o["oid"], p["oid"])
                cands.append(dict(type="Consolidate with " + p["id"][:8], feasible=sol is not None,
                                  why=None if sol else ("combined order exceeds batch limit" if not fits else "no common time window" if rr >= dd else "no valid plan found in the time limit" if unk else "breaks deadlines or capacity"),
                                  dphi=None if not sol else round(sol["phi_eur"] - base["phi_eur"], 1),
                                  risk_before=round(o["ph"], 3), risk_after=round(new_p, 3)))
        cur = base["plan"][fid]["line"]
        for l in SC.L:
            if l != cur:
                ok = SC.eligible(o, l) and o["q"] <= SC.ASSUMPTIONS["lines"][l]["max_batch_t"]
                sol = SC.solve(orders, ADJ_T, force_line=(fid, l), hint=base["plan"]) if ok else None
                unk = bool(sol) and sol.get("status") == "unknown"; sol = None if unk else sol
                if sol and sol["phi_eur"] < BETTER[0]["phi_eur"] - 0.5: BETTER[0] = sol
                cands.append(dict(type=f"Move to {l}", feasible=sol is not None,
                                  why=None if sol else ("not eligible on this line" if not ok else "no valid plan found in the time limit" if unk else "breaks deadlines or capacity"),
                                  dphi=None if not sol else round(sol["phi_eur"] - base["phi_eur"], 1),
                                  risk_before=round(o["ph"], 3), risk_after=round(o["ph"], 3)))
        prev = None
        for l2, sq in base["seq"].items():
            if fid in sq and sq.index(fid) > 0: prev = sq[sq.index(fid) - 1]
        comp = sorted([p for p in orders if p["id"] != fid and p["id"] != prev and SC.changeover(p, o) <= 0.5
                       and any(SC.eligible(p, l) and SC.eligible(o, l) for l in SC.L)],
                      key=lambda p: (SC.changeover(p, o), abs(p["r"] - o["r"])))[:2]
        done = False
        for p in comp:
            for l in SC.L:
                if SC.eligible(p, l) and SC.eligible(o, l) and o["q"] <= SC.ASSUMPTIONS["lines"][l]["max_batch_t"] and p["q"] <= SC.ASSUMPTIONS["lines"][l]["max_batch_t"]:
                    sol = SC.solve(orders, ADJ_T, force_after=(p["id"], fid, l), hint=base["plan"])
                    unk = bool(sol) and sol.get("status") == "unknown"; sol = None if unk else sol
                    if sol and sol["phi_eur"] < BETTER[0]["phi_eur"] - 0.5: BETTER[0] = sol
                    cands.append(dict(type=f"Run right after {p['id'][:8]} on {l}", feasible=sol is not None,
                                      why=None if sol else ("no valid plan found in the time limit" if unk else "breaks deadlines or capacity"),
                                      dphi=None if not sol else round(sol["phi_eur"] - base["phi_eur"], 1),
                                      risk_before=round(o["ph"], 3), risk_after=round(o["ph"], 3)))
                    done = sol is not None
                    break
            if done:
                break
        if not comp:
            already = prev is not None and SC.changeover(next(p for p in orders if p["id"] == prev), o) <= 0.5
            cands.append(dict(type="Run right after a compatible order", feasible=False,
                              why="already runs right after a compatible order" if already else "no compatible order this week",
                              dphi=None, risk_before=round(o["ph"], 3), risk_after=round(o["ph"], 3)))
        res.append(dict(id=fid, item=o["item_id"][:6], tonnes=round(o["q"], 1), risk=round(o["ph"], 3),
                        line=cur, start_h=round(base["plan"][fid]["start"] / 60, 1),
                        any_feasible=any(c["feasible"] for c in cands), options=cands))
    return res

def run_week(monday, keep_plan=False):
    t0 = time.time(); w, orders = week_orders(monday)
    g, gok = SC.greedy(orders)
    base = SC.solve(orders, BASE_T, hint=g)
    if base is None or base.get("status") == "unknown":
        return dict(week=str(monday.date()), n_orders=len(w), infeasible=True, greedy_ok=gok,
                    reason="proven infeasible under the assumptions" if base is None else "no plan found in time")
    flagged = [o["id"] for o in orders if o["ph"] >= TAU]
    for it in range(2):
        BETTER[0] = base
        res = check(orders, base, flagged, w)
        if BETTER[0] is base: break
        nb = SC.solve(orders, BASE_T, hint=BETTER[0]["plan"])
        base = nb if (nb and nb.get("status") != "unknown" and nb["phi_eur"] <= BETTER[0]["phi_eur"]) else BETTER[0]
    share = sum(r["any_feasible"] for r in res) / len(res) if res else None
    out = dict(week=str(monday.date()), n_orders=len(w), n_jobs=len(orders), tonnes=round(w.tonnes.sum(), 1),
               setup_eur=base["setup_eur"], cmax_h=base["cmax_h"], phi_eur=base["phi_eur"], status=base["status"],
               n_flagged=len(res), feasible_adjustment_share=share,
               by_type={k: sum(any(c["feasible"] and c["type"].startswith(k) for c in r["options"]) for r in res)
                        for k in ["Consolidate", "Move to", "Run right after"]},
               consolidation_possible=sum(any(c["type"].startswith("Consolidate") for c in r["options"]) for r in res),
               flagged=res, secs=round(time.time() - t0))
    if keep_plan:
        out["plan"] = {k: dict(v, item=next(o["item_id"][:6] for o in orders if o["id"] == k),
                               q=round(next(o["q"] for o in orders if o["id"] == k), 1),
                               ph=round(next(o["ph"] for o in orders if o["id"] == k), 3)) for k, v in base["plan"].items()}
        out["seq"] = base["seq"]
    return out

if __name__ == "__main__":
    mondays = sorted({(d - pd.Timedelta(days=d.weekday())).normalize() for d in te.date})
    mondays = [m for m in mondays if m >= pd.Timestamp("2026-01-05") and m <= pd.Timestamp("2026-06-22")]
    demo = pd.Timestamp("2026-02-23")
    sample = [demo] + [m for k, m in enumerate(mondays) if k % 3 == 0 and m != demo]
    which = sys.argv[3] if len(sys.argv) > 3 else "sample"
    sample = [demo] + [m for k, m in enumerate(mondays) if k % 4 == 1 and m != demo]
    if which == "list":
        print(" ".join(str(m.date()) for m in sample)); sys.exit()
    weeks = [demo] if which == "demo" else (mondays if which == "all" else (sample if which == "sample" else [pd.Timestamp(which)]))
    results = []
    for m in weeks:
        r = run_week(m, keep_plan=(m == demo)); results.append(r)
        print(r["week"], "orders", r.get("n_orders"), "flagged", r.get("n_flagged"), "share", r.get("feasible_adjustment_share"),
              "by", r.get("by_type"), "phi", r.get("phi_eur"), r.get("status"), r.get("secs"), "s", flush=True)
    json.dump(dict(assumptions=SC.ASSUMPTIONS, tau=TAU, worked_example=SC.worked_example(), weeks=results),
              open(f"/home/claude/g13/fb/sched_{which}.json", "w"), indent=1, default=str)
