import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from fastapi.testclient import TestClient

from felt_value.model import PRESETS, Params, simulate, fix_economics
from felt_value import population as pop, calibration as cal, optimize as opt
from api.index import app

M = PRESETS.set_index("name")


def test_matches_web_simulator():
    """Same numbers as the JavaScript simulator for the four presets."""
    b = simulate(M)
    assert list(b["tier"]) == ["Green", "Gold", "Reserve", "Gold"]
    assert b["felt"].round(1).tolist() == [-3.9, -0.7, 28.2, 7.9]
    assert b.loc["Casual app user", "visits_per_free_old"] == 17
    assert b.loc["Casual app user", "visits_per_free_new"] == 23
    assert list(b["framing_model"]) == ["integrate", "integrate", "segregate", "segregate"]


def test_fix_costs():
    e = fix_economics(M).set_index(["member", "fix"])
    assert e.loc[("Superfan", "f3"), "cost"] == pytest.approx(25.48, abs=0.01)
    assert e.loc[("Casual app user", "f2"), "lift"] == pytest.approx(0)
    assert e.loc[("Superfan", "f2"), "cost"] == 0


def test_loss_aversion_monotone():
    lo = simulate(M, Params(lam=1.5))["felt"]["Casual app user"]
    hi = simulate(M, Params(lam=3.0))["felt"]["Casual app user"]
    assert hi < lo < 0


def test_population_and_segments():
    m = pop.generate(2000, seed=1)
    assert len(m) == 2000 and m["visits"].between(0.25, 14).all()
    labels, k, scores, ari = pop.segment(m, k=4)
    assert k == 4 and len(set(labels)) == 4 and set(scores) == set(range(2, 8))


def test_calibration_recovers_lambda():
    f = cal.fit(cal.simulate_survey(n=400, lam=2.25, heterogeneity=0.0, seed=5))
    assert f["lam_ci"][0] < 2.25 < f["lam_ci"][1]


def test_optimizer_respects_budget():
    m = pop.generate(2000, seed=2)
    labels, *_ = pop.segment(m, k=3)
    t = opt.option_table(m, labels)
    r = opt.allocate(t, 3000)
    assert r["spent"] <= 3000 + 1e-6 and r["felt_gain"] > 0
    shares = {}
    for a in r["allocation"]:
        shares[a["segment"]] = shares.get(a["segment"], 0) + a["share"]
    assert all(v <= 1 + 1e-6 for v in shares.values())


@pytest.mark.parametrize("path", ["member/uncertainty", "member/sensitivity", "population", "optimize", "calibrate"])
def test_api(path):
    c = TestClient(app)
    r = c.post(f"/api/{path}", json={})
    assert r.status_code == 200, r.text
