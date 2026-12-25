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


def test_survey_wide_and_long_formats():
    from felt_value import survey
    d = survey.parse(survey.template_csv())
    assert d["layout"] == "wide" and d["n"] == 6 and d["answers"] == 48
    d2 = survey.parse("respondent,loss,gain,accept\na,10,20,Yes\na,20,30,No\nb,10,20,\n")
    assert d2["layout"] == "long" and d2["answers"] == 2 and d2["skipped"] == 1


def test_survey_rejects_bad_input():
    from felt_value import survey
    with pytest.raises(ValueError):
        survey.parse("name,age\nx,3\n")
    with pytest.raises(ValueError):
        survey.sheet_csv_url("https://evil.example.com/spreadsheets/d/abc")
    assert survey.sheet_csv_url("https://docs.google.com/spreadsheets/d/AbC_1/edit#gid=7").endswith("/AbC_1/export?format=csv&gid=7")


def test_survey_api_recovers_lambda():
    from felt_value import survey
    rng = np.random.default_rng(9)
    head = ["Timestamp"] + [f"You lose ${l} but gain ${g}. Accept?" for l, g in survey.TEMPLATE_OFFERS]
    rows = [",".join(head)]
    for i in range(300):
        rows.append(",".join([str(i)] + ["Yes" if g**0.88 - 2.6 * l**0.88 + rng.logistic(0, 4) > 0 else "No"
                                         for l, g in survey.TEMPLATE_OFFERS]))
    r = TestClient(app).post("/api/survey/fit", json={"csv": "\n".join(rows)})
    assert r.status_code == 200, r.text
    f = r.json()["fit"]
    assert f["lam_ci"][0] < 2.6 < f["lam_ci"][1]
    assert TestClient(app).post("/api/survey/fit", json={"csv": "a,b\n1,2"}).status_code == 422
    assert TestClient(app).get("/api/survey/template").status_code == 200
