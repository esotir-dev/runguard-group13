import json, math, sys, importlib.util
import numpy as np, pandas as pd
from ortools.sat.python import cp_model

ASSUMPTIONS = {
    "lines": {
        "L1": {"name": "Small-die line", "rate_t_per_h": 6.0, "max_batch_t": 30.0,
               "eligible": "crumbles and pellets up to 4.5 mm"},
        "L2": {"name": "Large-die line", "rate_t_per_h": 10.0, "max_batch_t": 60.0,
               "eligible": "pellets from 2.0 mm (no crumbles)"},
    },
    "changeover_h": {"same product": 0.0, "same pellet size and type": 0.5,
                     "different pellet size (die change)": 1.5, "extra if floating <-> sinking": 0.5,
                     "crumble <-> pellet": 2.0},
    "changeover_cost_eur_per_h": 300,
    "lambda_eur_per_h": 50,
    "release": "start of the day two days before the order's production date (materials available)",
    "deadline": "end of the day two days after the order's production date (delivery), within the week",
    "horizon": "one week, Monday 00:00 to Sunday 24:00",
    "tau": "RunGuard High-tier cutoff (risk score of the 20th percentile on the 2026 back-test)",
}
L = ["L1", "L2"]

def eligible(o, line):
    mm, cr = o["pellet_mm"], o["crumble"]
    if line == "L1":
        return bool(cr == 1 or (not math.isnan(mm) and mm <= 4.5) or (math.isnan(mm) and cr == 0))
    return bool(cr == 0 and (math.isnan(mm) or mm >= 2.0))

def changeover(a, b):
    if a["item_id"] == b["item_id"]:
        return 0.0
    if a["crumble"] != b["crumble"]:
        h = 2.0
    elif a["crumble"] == 1 or (a["pellet_mm"] == b["pellet_mm"]) or (math.isnan(a["pellet_mm"]) and math.isnan(b["pellet_mm"])):
        h = 0.5
    else:
        h = 1.5
    if a["floating"] != b["floating"]:
        h += 0.5
    return h

def solve(orders, time_limit=10.0, force_line=None, force_after=None, hint=None):
    m = cp_model.CpModel(); n = len(orders); H = 7 * 24 * 60
    lam = ASSUMPTIONS["lambda_eur_per_h"]; cph = ASSUMPTIONS["changeover_cost_eur_per_h"]
    s, e, x, dur = {}, {}, {}, {}
    for i, o in enumerate(orders):
        s[i] = m.NewIntVar(0, H, f"s{i}"); e[i] = m.NewIntVar(0, H, f"e{i}")
        m.Add(s[i] >= o["r"]); m.Add(e[i] <= o["d"])
        lits = []
        for l in L:
            ok = eligible(o, l) and o["q"] <= ASSUMPTIONS["lines"][l]["max_batch_t"] + 1e-9
            if force_line and force_line[0] == o["id"] and force_line[1] != l:
                ok = False
            if ok:
                x[i, l] = m.NewBoolVar(f"x{i}{l}")
                dur[i, l] = int(round(o["q"] / ASSUMPTIONS["lines"][l]["rate_t_per_h"] * 60))
                m.Add(e[i] == s[i] + dur[i, l]).OnlyEnforceIf(x[i, l]); lits.append(x[i, l])
        if not lits:
            return None
        m.AddExactlyOne(lits)
    cmax = m.NewIntVar(0, H, "cmax")
    for i in range(n):
        m.Add(cmax >= e[i])
    cost_terms = []; arcs_lit = {}
    for l in L:
        arcs = []
        node = [i for i in range(n) if (i, l) in x]
        for i in node:
            arcs.append((0, i + 1, m.NewBoolVar(""))); arcs.append((i + 1, 0, m.NewBoolVar("")))
            arcs.append((i + 1, i + 1, x[i, l].Not()))
            m.AddImplication(arcs[-3][2], x[i, l]); m.AddImplication(arcs[-2][2], x[i, l])
        for i in node:
            for j in node:
                if i == j:
                    continue
                b = m.NewBoolVar(f"a{i}_{j}{l}"); arcs.append((i + 1, j + 1, b)); arcs_lit[i, j, l] = b
                m.AddImplication(b, x[i, l]); m.AddImplication(b, x[j, l])
                sig = changeover(orders[i], orders[j])
                m.Add(s[j] >= e[i] + int(round(sig * 60))).OnlyEnforceIf(b)
                if sig > 0:
                    cost_terms.append(int(round(sig * cph)) * b)
        empty = m.NewBoolVar(f"empty{l}"); arcs.append((0, 0, empty))
        m.AddCircuit(arcs)
    if force_after:
        p, q, l = force_after
        ip = [k for k, o in enumerate(orders) if o["id"] == p][0]; iq = [k for k, o in enumerate(orders) if o["id"] == q][0]
        if (ip, iq, l) not in arcs_lit:
            return None
        m.Add(arcs_lit[ip, iq, l] == 1)
    m.Minimize(60 * sum(cost_terms) + lam * cmax)
    if hint:
        for i, o in enumerate(orders):
            if o["id"] in hint:
                m.AddHint(s[i], hint[o["id"]]["start"])
                for l in L:
                    if (i, l) in x:
                        m.AddHint(x[i, l], 1 if hint[o["id"]]["line"] == l else 0)
    sol = cp_model.CpSolver(); sol.parameters.max_time_in_seconds = time_limit; sol.parameters.num_workers = 4
    st = sol.Solve(m)
    if st == cp_model.INFEASIBLE:
        return None
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"status": "unknown"}
    plan = {}
    for i, o in enumerate(orders):
        line = [l for l in L if (i, l) in x and sol.Value(x[i, l])][0]
        plan[o["id"]] = {"line": line, "start": sol.Value(s[i]), "end": sol.Value(e[i])}
    setup = sum(int(round(changeover(orders[i], orders[j]) * cph)) for (i, j, l), b in arcs_lit.items() if sol.Value(b))
    cm = sol.Value(cmax) / 60
    seq = {l: sorted([k for k in plan if plan[k]["line"] == l], key=lambda k: plan[k]["start"]) for l in L}
    return {"plan": plan, "setup_eur": setup, "cmax_h": round(cm, 2), "phi_eur": round(setup + lam * cm, 1),
            "status": "optimal" if st == cp_model.OPTIMAL else "feasible", "seq": seq}

def worked_example():
    out = []
    for name, seq, setups in [("P1, Q, P2", 2 + 1 + 2 + 2 * 0.5, 160), ("P1, P2, Q", 2 + 2 + 0.5 + 1, 80)]:
        out.append({"sequence": name, "C_setup": setups, "C_max_h": seq, "Phi": setups + 20 * seq})
    return out

def greedy(orders):
    free = {l: 0 for l in L}; last = {l: None for l in L}; plan = {}
    for o in sorted(orders, key=lambda o: (o["d"], o["r"])):
        best = None
        for l in L:
            if not (eligible(o, l) and o["q"] <= ASSUMPTIONS["lines"][l]["max_batch_t"] + 1e-9):
                continue
            sig = 0 if last[l] is None else changeover(last[l], o)
            st = max(o["r"], free[l] + int(round(sig * 60)))
            en = st + int(round(o["q"] / ASSUMPTIONS["lines"][l]["rate_t_per_h"] * 60))
            if best is None or en < best[2]:
                best = (l, st, en)
        l, st, en = best; plan[o["id"]] = {"line": l, "start": st, "end": en}; free[l] = en; last[l] = o
    ok = all(plan[o["id"]]["end"] <= o["d"] for o in orders)
    return plan, ok
