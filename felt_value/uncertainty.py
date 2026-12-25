"""Monte Carlo uncertainty and one-at-a-time (tornado) sensitivity for one member."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .model import Params, simulate

# Priors for uncertain inputs: (low, central, high) used for triangular draws and tornado bounds.
# λ range spans published estimates (≈1.5–3); α 0.7–0.95; cost basis 25–100% of retail.
PRIORS = {
    "lam": (1.5, 2.25, 3.0),
    "alpha": (0.70, 0.88, 0.95),
    "cost_basis": (0.25, 0.40, 1.0),
    "mod_value": (0.5, 0.8, 1.2),
}
LABELS = {"lam": "Loss aversion λ", "alpha": "Curvature α", "cost_basis": "Cost per $1 of free drinks",
          "mod_value": "Value of a Free Mod Monday"}


def _one(member: pd.DataFrame, p: Params) -> dict:
    b = simulate(member, p)
    out = {"felt": float(b["felt"].iat[0]), "objective": float(b["objective"].iat[0])}
    for k in ("f1", "f2", "f3"):
        r = simulate(member, p, **{k: True})
        lift = float(r["felt"].iat[0] - b["felt"].iat[0])
        cost = max(0.0, float(r["reward_new"].iat[0] - b["reward_new"].iat[0]) * p.cost_basis)
        out[f"{k}_lift"], out[f"{k}_cost"] = lift, cost
        out[f"{k}_ratio"] = lift / cost if cost > 0.005 else (np.inf if lift > 0.05 else 0.0)
    return out


def monte_carlo(member: pd.DataFrame, base: Params = Params(), n: int = 3000, seed: int = 11,
                priors: dict | None = None) -> pd.DataFrame:
    """Draw uncertain parameters, re-run the member n times (vectorized by repeating the row)."""
    pr = {**PRIORS, **(priors or {})}
    rng = np.random.default_rng(seed)
    draws = {k: rng.triangular(*pr[k], size=n) for k in pr}
    rep = pd.concat([member] * n, ignore_index=True)
    # Vectorized over draws: value-function parameters differ per row, so evaluate it here.
    res, sims = {}, {}
    for key, kw in {"base": {}, "f1": {"f1": True}, "f2": {"f2": True}, "f3": {"f3": True}}.items():
        s = simulate(rep, base.with_(mod_value=1.0), f1=kw.get("f1", False), f3=kw.get("f3", False))
        L = s["rewards_change"].to_numpy()
        G = rep["mods"].to_numpy() * draws["mod_value"]
        a, lam = draws["alpha"], draws["lam"]
        integ = value_vec(L + G, a, lam)
        seg = value_vec(L, a, lam) + rep["mods"].to_numpy() * value_vec(draws["mod_value"], a, lam)
        felt = np.maximum(integ, seg) if key == "f2" else integ
        sims[key] = (felt, s["reward_new"].to_numpy(), L + G)
    res["felt"] = sims["base"][0]
    res["objective"] = sims["base"][2]
    for k in ("f1", "f2", "f3"):
        lift = sims[k][0] - sims["base"][0]
        cost = np.maximum(0, (sims[k][1] - sims["base"][1]) * draws["cost_basis"])
        res[f"{k}_lift"], res[f"{k}_cost"] = lift, cost
        res[f"{k}_ratio"] = np.where(cost > 0.005, lift / np.where(cost > 0.005, cost, 1),
                                     np.where(lift > 0.05, np.inf, 0.0))
    df = pd.DataFrame(res)
    for k in pr:
        df[k] = draws[k]
    return df


def value_vec(x, alpha, lam):
    x = np.asarray(x, float)
    a = np.abs(x) ** alpha
    return np.where(x >= 0, a, -lam * a)


def summarize(mc: pd.DataFrame) -> dict:
    q = lambda s: {"p10": float(np.percentile(s, 10)), "p50": float(np.percentile(s, 50)),
                   "p90": float(np.percentile(s, 90)), "mean": float(np.mean(s))}
    ratios = mc[["f1_ratio", "f2_ratio", "f3_ratio"]].to_numpy()
    lifts = mc[["f1_lift", "f2_lift", "f3_lift"]].to_numpy()
    useful = lifts > 0.05
    best_ratio = np.where(useful.any(1), np.argmax(np.where(useful, ratios, -np.inf), 1), -1)
    best_lift = np.where(useful.any(1), np.argmax(lifts, 1), -1)
    keys = ["f1", "f2", "f3"]
    hist, edges = np.histogram(mc["felt"], bins=30)
    return {
        "felt": q(mc["felt"]), "objective": q(mc["objective"]),
        "p_feels_loss": float((mc["felt"] < 0).mean()),
        "fixes": {k: {"lift": q(mc[f"{k}_lift"]), "cost": q(mc[f"{k}_cost"]),
                      "p_best_value": float((best_ratio == i).mean()),
                      "p_biggest_lift": float((best_lift == i).mean())} for i, k in enumerate(keys)},
        "p_no_fix_helps": float((best_ratio == -1).mean()),
        "histogram": {"counts": hist.tolist(), "edges": edges.tolist()},
    }


def tornado(member: pd.DataFrame, base: Params = Params(), metric: str = "felt", priors: dict | None = None):
    """Swing in a metric when each input moves from its low to its high value, others held at central."""
    pr = {**PRIORS, **(priors or {})}
    central = base.with_(**{k: v[1] for k, v in pr.items()})
    mid = _one(member, central)[metric]
    rows = []
    for k, (lo, _, hi) in pr.items():
        a = _one(member, central.with_(**{k: lo}))[metric]
        b = _one(member, central.with_(**{k: hi}))[metric]
        rows.append({"param": k, "label": LABELS[k], "low_value": lo, "high_value": hi,
                     "at_low": a, "at_high": b, "swing": abs(b - a)})
    rows.sort(key=lambda r: -r["swing"])
    return {"metric": metric, "central": mid, "bars": rows}
