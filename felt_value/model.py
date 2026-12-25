"""Core model, vectorized over members (a pandas DataFrame).

Member columns: visits (per week), ticket ($), drink ($ of usual drink), mods (Free Mod Mondays/yr), reload (bool).
Ported 1:1 from the v2 HTML simulator so both give the same answers.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd

FIXES = {"f1": "Fix 1 · Road to Gold", "f2": "Fix 2 · Framing each win", "f3": "Fix 3 · Smart Reload default"}

PRESETS = pd.DataFrame([
    dict(name="Casual app user", visits=1, ticket=6.0, drink=6.5, mods=4, reload=True),
    dict(name="Weekday regular", visits=3, ticket=6.5, drink=6.5, mods=12, reload=True),
    dict(name="Superfan", visits=7, ticket=8.0, drink=7.0, mods=30, reload=True),
    dict(name="Pays by card", visits=2, ticket=6.0, drink=6.5, mods=8, reload=False),
])


@dataclass(frozen=True)
class Params:
    alpha: float = 0.88          # value-function curvature (Tversky & Kahneman 1992)
    lam: float = 2.25            # loss aversion
    mod_value: float = 0.80      # $ value of one Free Mod Monday (sample assumption)
    reward_cap: float = 10.0     # new 200-Star reward capped at $10
    cost_basis: float = 1.0      # Starbucks' cost per $1 of free drinks (1 = retail)
    head_start: float = 75.0     # Fix 1 Stars
    smart_reload: float = 0.25   # Fix 3 extra Stars per $1
    gold: float = 500.0
    reserve: float = 2500.0

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)


def value(x, alpha: float = 0.88, lam: float = 2.25):
    """Prospect-theory value function v(x)."""
    x = np.asarray(x, dtype=float)
    a = np.abs(x) ** alpha
    return np.where(x >= 0, a, -lam * a)


def simulate(m: pd.DataFrame, p: Params = Params(), f1=False, f2=False, f3=False) -> pd.DataFrame:
    """Old vs. new program for every member, with any fixes switched on."""
    spend = m["visits"].to_numpy() * 52 * m["ticket"].to_numpy()
    rel = m["reload"].to_numpy().astype(bool)
    rl = np.where(rel, 0.5, 0.0)
    sr = p.smart_reload if f3 else 0.0
    hs = p.head_start if f1 else 0.0
    gold = spend * (1 + rl + sr) + hs >= p.gold
    reserve = gold & (spend * (1.2 + rl + sr) + hs >= p.reserve)
    tier = np.where(reserve, "Reserve", np.where(gold, "Gold", "Green"))
    base = np.where(reserve, 1.7, np.where(gold, 1.2, 1.0))
    rate = base + rl + sr
    rate_old = 1 + rel.astype(float)
    s_old, s_new = spend * rate_old, spend * rate + hs
    d = m["drink"].to_numpy()
    v_old = s_old / 200 * d
    v_new = s_new / 200 * np.minimum(d, p.reward_cap)
    L = v_new - v_old
    G = m["mods"].to_numpy() * p.mod_value
    D = L + G
    V = lambda x: value(x, p.alpha, p.lam)
    integ = V(D)
    seg = V(L) + m["mods"].to_numpy() * V(p.mod_value)
    felt = np.maximum(integ, seg) if f2 else integ
    return pd.DataFrame({
        "spend": spend, "tier": tier, "rate": rate, "rate_old": rate_old,
        "stars_old": s_old, "stars_new": s_new, "reward_old": v_old, "reward_new": v_new,
        "rewards_change": L, "perks": G, "objective": D,
        "felt_only_cut": V(L), "felt_integrated": integ, "felt_segregated": seg, "felt": felt,
        "visits_per_free_old": np.ceil(200 / (m["ticket"].to_numpy() * rate_old)),
        "visits_per_free_new": np.ceil(200 / (m["ticket"].to_numpy() * rate)),
        "framing_model": np.where(seg > integ, "segregate", "integrate"),
    }, index=m.index)


def fix_economics(m: pd.DataFrame, p: Params = Params()) -> pd.DataFrame:
    """Per member and fix: felt lift, $ cost to Starbucks a year, extra Stars, felt $ per $1."""
    b = simulate(m, p)
    rows = []
    for k, kw in {"f1": dict(f1=True), "f2": dict(f2=True), "f3": dict(f3=True),
                  "all": dict(f1=True, f2=True, f3=True)}.items():
        r = simulate(m, p, **kw)
        lift = r["felt"] - b["felt"]
        cost = np.maximum(0, (r["reward_new"] - b["reward_new"]) * p.cost_basis)
        rows.append(pd.DataFrame({"member": m.index, "fix": k, "lift": lift.to_numpy(),
                                  "cost": cost.to_numpy(),
                                  "stars": (r["stars_new"] - b["stars_new"]).to_numpy(),
                                  "tier_after": r["tier"].to_numpy()}))
    out = pd.concat(rows, ignore_index=True)
    out["per_dollar"] = np.where(out["cost"] > 0.005, out["lift"] / out["cost"].where(out["cost"] > 0.005),
                                 np.where(out["lift"] > 0.05, np.inf, 0.0))
    return out
