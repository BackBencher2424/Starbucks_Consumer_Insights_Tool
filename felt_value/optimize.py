"""Budget allocation: which fix to give which segment for the most felt value per dollar.

Linear program over x[s, o] = share of segment s that gets option o (f1, f3, or both).
Framing (Fix 2) is free and never lowers felt value, so it is applied to everyone first.
  maximize   Σ_s Σ_o x[s,o] · lift[s,o]
  subject to Σ_s Σ_o x[s,o] · cost[s,o] ≤ budget,   Σ_o x[s,o] ≤ 1,   x ≥ 0
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from .model import Params, simulate

OPTIONS = {"f1": dict(f1=True), "f3": dict(f3=True), "f1+f3": dict(f1=True, f3=True)}


def option_table(m: pd.DataFrame, labels: np.ndarray, p: Params = Params()) -> pd.DataFrame:
    m = m.reset_index(drop=True)
    b = simulate(m, p, f2=True)
    rows = []
    for o, kw in OPTIONS.items():
        r = simulate(m, p, f2=True, **kw)
        d = pd.DataFrame({"segment": labels, "lift": r["felt"] - b["felt"],
                          "cost": np.maximum(0, (r["reward_new"] - b["reward_new"]) * p.cost_basis)})
        g = d.groupby("segment").sum().reset_index()
        g["option"] = o
        rows.append(g)
    t = pd.concat(rows, ignore_index=True)
    t["members"] = t["segment"].map(pd.Series(labels).value_counts())
    return t


def allocate(t: pd.DataFrame, budget: float) -> dict:
    segs = sorted(t["segment"].unique())
    c = -t["lift"].to_numpy()
    A = [t["cost"].to_numpy()]
    bnd = [budget]
    for s in segs:
        A.append((t["segment"] == s).to_numpy().astype(float))
        bnd.append(1.0)
    r = linprog(c, A_ub=np.array(A), b_ub=np.array(bnd), bounds=(0, 1), method="highs")
    x = np.clip(r.x, 0, 1)
    t = t.assign(share=x)
    alloc = [{"segment": int(s), "option": row.option, "share": float(row.share),
              "members": int(round(row.share * row.members)), "lift": float(row.share * row.lift),
              "cost": float(row.share * row.cost)}
             for s in segs for row in t[t.segment == s].itertuples() if row.share > 1e-6]
    return {"budget": float(budget), "spent": float((x * t["cost"]).sum()),
            "felt_gain": float((x * t["lift"]).sum()), "allocation": alloc}


def frontier(t: pd.DataFrame, points: int = 16) -> list[dict]:
    max_cost = float(t.groupby("segment")["cost"].max().sum())
    return [{"budget": b, "felt_gain": allocate(t, b)["felt_gain"]}
            for b in np.linspace(0, max_cost, points)]
