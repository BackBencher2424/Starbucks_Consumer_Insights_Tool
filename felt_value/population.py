"""Synthetic member population and behavioral segmentation.

No customer-level Starbucks data is public, so members are drawn from a persona mixture
whose parameters are stated assumptions (see PERSONAS). Segments are then discovered with
K-means on standardized behavior, without using the persona labels, and checked against them.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .model import Params, simulate, fix_economics

# share, median visits/week, visit spread (log sd), ticket mean, sd, P(reloads), Free Mod Mondays mean
PERSONAS = {
    "Casual app user": dict(share=0.45, visits=1.0, vsd=0.45, ticket=6.0, tsd=1.2, reload=0.55, mods=4),
    "Weekday regular": dict(share=0.30, visits=3.0, vsd=0.30, ticket=6.5, tsd=1.2, reload=0.70, mods=12),
    "Superfan":        dict(share=0.10, visits=6.5, vsd=0.25, ticket=8.0, tsd=1.5, reload=0.85, mods=28),
    "Pays by card":    dict(share=0.15, visits=1.8, vsd=0.45, ticket=6.2, tsd=1.2, reload=0.05, mods=6),
}
FEATURES = ["log_visits", "ticket", "drink", "mods", "reload"]


def generate(n: int = 5000, seed: int = 7, mix: dict[str, float] | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(PERSONAS)
    w = np.array([(mix or {}).get(k, PERSONAS[k]["share"]) for k in names], float)
    w = w / w.sum()
    persona = rng.choice(len(names), size=n, p=w)
    P = [PERSONAS[k] for k in names]
    g = lambda key: np.array([P[i][key] for i in persona])
    visits = np.clip(np.exp(rng.normal(np.log(g("visits")), g("vsd"))), 0.25, 14)
    ticket = np.clip(rng.normal(g("ticket"), g("tsd")), 3, 20)
    drink = np.clip(ticket * rng.normal(1.05, 0.12, n), 3, 12)
    mods = np.minimum(rng.poisson(g("mods")), np.minimum(52, np.round(visits * 52 / 5))).astype(int)
    reload = rng.random(n) < g("reload")
    return pd.DataFrame({"persona": np.array(names)[persona], "visits": visits.round(2),
                         "ticket": ticket.round(2), "drink": drink.round(2), "mods": mods, "reload": reload})


def _X(m: pd.DataFrame) -> np.ndarray:
    f = pd.DataFrame({"log_visits": np.log(m["visits"]), "ticket": m["ticket"], "drink": m["drink"],
                      "mods": m["mods"], "reload": m["reload"].astype(float)})
    return StandardScaler().fit_transform(f[FEATURES])


def segment(m: pd.DataFrame, k: int | None = 4, seed: int = 7, k_range=range(2, 8)):
    """K-means segments, with silhouette scores for each k as a diagnostic.

    Default k = 4 (one per hypothesized persona). Pass k=None to take the k with the best silhouette.
    Real behavior forms overlapping clouds rather than crisp groups, so silhouettes are modest.
    """
    X = _X(m)
    scores = {}
    idx = np.random.default_rng(seed).choice(len(m), size=min(2000, len(m)), replace=False)
    for kk in k_range:
        lab = KMeans(kk, n_init=10, random_state=seed).fit_predict(X[idx])
        scores[kk] = float(silhouette_score(X[idx], lab))
    if k is None:
        k = max(scores, key=scores.get)
    km = KMeans(k, n_init=10, random_state=seed).fit(X)
    labels = km.labels_
    ari = float(adjusted_rand_score(m["persona"], labels)) if "persona" in m else None
    return labels, k, scores, ari


def _name(row) -> str:
    v, rl = row["visits"], row["reload"]
    freq = "Superfans" if v >= 5 else "Regulars" if v >= 2.2 else "Occasional"
    pay = "reloaders" if rl >= 0.5 else "card payers"
    return f"{freq}, {pay}"


def profile(m: pd.DataFrame, labels: np.ndarray, p: Params = Params()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-segment profile and per-segment fix economics (totals across members)."""
    m = m.reset_index(drop=True).assign(segment=labels)
    sim = simulate(m, p)
    eco = fix_economics(m, p)
    eco["segment"] = labels[eco["member"].to_numpy()]
    d = pd.concat([m, sim], axis=1)
    prof = d.groupby("segment").agg(
        members=("visits", "size"), visits=("visits", "mean"), ticket=("ticket", "mean"),
        drink=("drink", "mean"), mods=("mods", "mean"), reload=("reload", "mean"),
        objective=("objective", "mean"), felt=("felt", "mean"),
        losers=("objective", lambda x: float((x < 0).mean())),
        integrate=("framing_model", lambda x: float((x == "integrate").mean())),
        green=("tier", lambda x: float((x == "Green").mean())),
        gold=("tier", lambda x: float((x == "Gold").mean())),
        reserve=("tier", lambda x: float((x == "Reserve").mean())),
        top_persona=("persona", lambda x: x.mode().iat[0]) if "persona" in d else ("visits", "size"),
    )
    prof["name"] = prof.apply(_name, axis=1)
    dup = prof["name"].duplicated(keep=False)
    prof.loc[dup, "name"] = prof.loc[dup].apply(lambda r: f"{r['name']} (${r['ticket']:.2f} ticket)", axis=1)
    fx = eco.groupby(["segment", "fix"]).agg(lift=("lift", "sum"), cost=("cost", "sum"),
                                             stars=("stars", "sum")).reset_index()
    fx["per_dollar"] = np.where(fx["cost"] > 0.01, fx["lift"] / fx["cost"].where(fx["cost"] > 0.01),
                                np.where(fx["lift"] > 0.01, np.inf, 0.0))
    return prof, fx
