"""Analytics API for the Starbucks Rewards - Value Simulator (FastAPI, deployed as a Vercel Python function).

All routes live under /api/*; vercel.json rewrites them to this file. Interactive docs: /api/docs.
"""
from __future__ import annotations
import math
import os
import sys
from functools import lru_cache
from typing import Literal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from felt_value.model import Params, PRESETS
from felt_value import population as pop, uncertainty as unc, calibration as cal, optimize as opt

app = FastAPI(title="Starbucks Rewards - Value Simulator API", version="3.0",
              docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)


def clean(o):
    """Make numpy / inf / NaN JSON-safe."""
    if isinstance(o, pd.DataFrame):
        return clean(o.to_dict("records"))
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(o, np.bool_):
        return bool(o)
    return o


class Member(BaseModel):
    visits: float = Field(1, ge=0.25, le=14)
    ticket: float = Field(6, ge=3, le=20)
    drink: float = Field(6.5, ge=3, le=12)
    mods: int = Field(4, ge=0, le=52)
    reload: bool = True

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([self.model_dump()])


class Settings(BaseModel):
    lam: float = Field(2.25, ge=1, le=3.5)
    cost_basis: float = Field(1.0, ge=0.2, le=1)

    def params(self) -> Params:
        return Params(lam=self.lam, cost_basis=self.cost_basis)


class MemberReq(BaseModel):
    member: Member = Member()
    settings: Settings = Settings()
    draws: int = Field(3000, ge=200, le=20000)


class TornadoReq(BaseModel):
    member: Member = Member()
    settings: Settings = Settings()
    metric: Literal["felt", "f1_lift", "f3_lift", "f1_ratio", "f3_ratio"] = "felt"


class PopReq(BaseModel):
    n: int = Field(5000, ge=500, le=20000)
    seed: int = 7
    k: int = Field(4, ge=2, le=7)
    settings: Settings = Settings()


class OptReq(PopReq):
    budget_per_member: float = Field(2.0, ge=0, le=50)


class CalReq(BaseModel):
    respondents: int = Field(300, ge=30, le=3000)
    questions: int = Field(8, ge=2, le=20)
    true_lam: float = Field(2.25, ge=1, le=4)
    noise: float = Field(4.0, ge=0.2, le=10)
    heterogeneity: float = Field(0.3, ge=0, le=1)
    seed: int = 3


@lru_cache(maxsize=16)
def _population(n: int, seed: int, k: int):
    m = pop.generate(n, seed)
    labels, k, scores, ari = pop.segment(m, k=k, seed=seed)
    return m, labels, scores, ari


@app.get("/api/health")
def health():
    return {"ok": True, "version": app.version}


@app.post("/api/member/uncertainty")
def member_uncertainty(req: MemberReq):
    mc = unc.monte_carlo(req.member.frame(), req.settings.params(), n=req.draws,
                         priors={"lam": (max(1, req.settings.lam - 0.75), req.settings.lam, req.settings.lam + 0.75)})
    return clean({"draws": req.draws, "priors": unc.PRIORS, **unc.summarize(mc)})


@app.post("/api/member/sensitivity")
def member_sensitivity(req: TornadoReq):
    return clean(unc.tornado(req.member.frame(), req.settings.params(), metric=req.metric))


@app.post("/api/population")
def population(req: PopReq):
    m, labels, scores, ari = _population(req.n, req.seed, req.k)
    p = req.settings.params()
    prof, fx = pop.profile(m, labels, p)
    rng = np.random.default_rng(1)
    idx = rng.choice(len(m), size=min(600, len(m)), replace=False)
    from felt_value.model import simulate
    sim = simulate(m.iloc[idx].reset_index(drop=True), p)
    sample = [{"visits": float(m["visits"].iat[i]), "objective": float(o), "felt": float(f), "segment": int(labels[i])}
              for i, o, f in zip(idx, sim["objective"], sim["felt"])]
    full = simulate(m, p)
    totals = {"members": len(m), "losers": float((full["objective"] < 0).mean()),
              "feel_loss": float((full["felt"] < 0).mean()),
              "objective_mean": float(full["objective"].mean()), "felt_mean": float(full["felt"].mean()),
              "integrate_share": float((full["framing_model"] == "integrate").mean()),
              "loss_amplification": float(full.loc[full["objective"] < 0, "felt"].sum() /
                                          min(-1e-9, full.loc[full["objective"] < 0, "objective"].sum()))}
    return clean({"segments": prof.reset_index().to_dict("records"), "fixes": fx.to_dict("records"),
                  "silhouette": scores, "ari_vs_personas": ari, "k": req.k, "sample": sample,
                  "totals": totals, "personas": pop.PERSONAS})


@app.post("/api/optimize")
def optimize(req: OptReq):
    m, labels, _, _ = _population(req.n, req.seed, req.k)
    p = req.settings.params()
    prof, _ = pop.profile(m, labels, p)
    t = opt.option_table(m, labels, p)
    budget = req.budget_per_member * len(m)
    res = opt.allocate(t, budget)
    names = prof["name"].to_dict()
    for a in res["allocation"]:
        a["name"] = names[a["segment"]]
    return clean({**res, "frontier": opt.frontier(t), "members": len(m),
                  "options": t.assign(name=t["segment"].map(names)).to_dict("records")})


@app.post("/api/calibrate")
def calibrate(req: CalReq):
    kw = dict(questions=req.questions, lam=req.true_lam, tau=req.noise, heterogeneity=req.heterogeneity)
    data = cal.simulate_survey(n=req.respondents, seed=req.seed, **kw)
    f = cal.fit(data)
    pw = cal.power(sizes=(50, 100, 200, 400, 800), reps=3, **kw)
    return clean({"fit": f, "truth": {"lam": req.true_lam}, "power": pw,
                  "sample_questions": [{"loss": float(x), "gain": float(y), "accept": bool(a)}
                                       for x, y, a in list(zip(data["x"], data["y"], data["accept"]))[:8]]})
