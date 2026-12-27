# Starbucks Rewards - Value Simulator: Python analytics edition

Built independently by Vishesh Goyal (MS Business Analytics, Boston University) as an extension of an MK 856 Consumer Insights course project on the 2026 Starbucks Rewards overhaul. Not affiliated with or endorsed by Starbucks.

Live: https://starbucks-consumer-insights-tool.vercel.app/

## What it is
- **Simulator (front end, instant):** one member's objective vs. felt change under prospect theory, tiers, stamp cards, framings, three fixes, what each fix costs and returns, and where the model disagrees with the course team's plan.
- **Analytics lab (Python API):**
  | Tab | Method | Library |
  |---|---|---|
  | Uncertainty | Monte Carlo (3,000 draws, triangular priors on λ, α, cost of a free drink, Mod Monday value): P10/P50/P90 and P(each fix is the best buy) | NumPy |
  | Sensitivity | One-at-a-time tornado analysis on felt change, fix lift or felt $ per $1 | NumPy |
  | Population & segments | 5,000 synthetic members from a persona mixture; K-means on standardized behavior; silhouette by k; adjusted Rand index vs. the hidden personas | pandas, scikit-learn |
  | Budget optimizer | Linear program: share of each segment that gets Fix 1, Fix 3 or both, maximizing felt value under a budget; efficient frontier | SciPy (HiGHS) |
  | Survey calibration | Simulated yes/no choice survey; logit model for λ by maximum likelihood with cluster-robust standard errors; log-likelihood profile; sample-size (power) curve | SciPy |

**Real survey responses:** the Survey calibration tab also reads real answers, from an uploaded CSV or a Google Sheets link (`POST /api/survey/fit`), and estimates your members' λ with a 95% CI, compares it with the published 2.25, and checks each offer's acceptance rate against the fitted model. One click uses the estimate in the simulator.
- Layout: one row per person, one Yes/No column per offer, with the loss and gain in the question text: "You lose $10 a year in free drinks but gain $25 a year in other perks. Would you accept this change?" (Google Forms response sheets work as they are). A long layout with columns `respondent, loss, gain, accept` also works.
- Template with eight recommended offers: `GET /api/survey/template` (the "Download a template" link).
- Google Sheets: share as "Anyone with the link: Viewer" or File > Share > Publish to web. Only docs.google.com links are fetched.

All population and survey data in the other tabs is **synthetic** and labeled as such; it stands in for data a real survey or loyalty export would supply.

## Repo layout
```
index.html            front end (static, plain JS + SVG charts)
api/index.py          FastAPI app; every /api/* route (docs at /api/docs)
felt_value/           the model package
  model.py            prospect-theory model, ported 1:1 from the JS simulator
  population.py       synthetic members, K-means segmentation, segment profiles
  uncertainty.py      Monte Carlo and tornado
  calibration.py      survey simulation and MLE for λ
  survey.py           reads real survey exports (wide or long CSV, Google Sheets links)
  optimize.py         budget allocation LP and frontier
tests/test_model.py   pytest: parity with the web app, estimator recovery, LP budget, API smoke tests
vercel.json           routes /api/* to the Python function
requirements.txt
dev.py                local server
```

## Run locally
```
pip install -r requirements.txt uvicorn pytest httpx
python dev.py           # http://localhost:8000, API docs at /api/docs
pytest -q               # 14 tests
```

## Deploy on Vercel (same project as today)
1. Copy every file and folder here into the root of the GitHub repo that Vercel deploys (it replaces the old `index.html`).
2. Commit and push. Vercel installs `requirements.txt` and turns `api/index.py` into a Python function automatically.
3. Keep the project's Framework Preset on **Other**.
4. Check `https://starbucks-consumer-insights-tool.vercel.app/api/health` returns `{"ok": true}`.

If the API isn't reachable, the simulator still works and the lab shows a short notice.

## Key assumptions
- Earning rules before/after March 10, 2026; tier thresholds; $10 reward cap (One Mile at a Time, 2026; Axios, Jan. 29, 2026).
- Prospect theory α = 0.88, λ = 2.25 (Tversky & Kahneman, 1992); framing per Thaler (1985).
- Fix cost = extra reward value given × cost per $1 of free drinks (default 100% of retail, the upper bound). Revenue upside of fixes is not modeled.
- Persona mix 45/30/10/15 (casual, regular, superfan, card payer) is an assumption.
- Calibration fixes α at 0.88 because α and logit noise are poorly identified together in yes/no data. With large person-to-person spread in λ, a pooled estimate runs slightly low; a mixed logit is the next refinement.

## Version history
- v1: single-member simulator.
- v2: cost side and model-vs-team callout (Prof. Mazar's feedback, Dec 8, 2026).
- v3: Python analytics API and lab.
- v3.1: reads real survey responses (CSV or Google Sheets) to calibrate λ.
- v3.6: shorter Simulator: inputs stay in view (sticky on desktop) beside the two headline numbers; details moved into sub-tabs (Stars & free drinks, Value curve, Framing, Fix costs, Insights, All sample members). Nothing removed.
- v3.5: Build a fix tab: design custom fixes (bonus Stars, earn rates, reloader bonus, Gold/Reserve thresholds, Stars per free drink, reward cap, framing, eligibility), compare with the three proposed fixes, save/edit/copy/delete (stored in the browser), and switch them on in the Simulator, where they also appear in the cost table.
- v3.4: top tabs (Overview, Simulator, Analytics lab, Assumptions & glossary) instead of one long scroll; tour, links and shared links switch tabs automatically. The earlier scrolling layout is kept separately.
- v3.3: new-user guidance: first-visit welcome card and 11-step guided tour (reopen from the header), a "How to use this app" section, plain-language help under each result and lab tab, tap/hover definitions for jargon, and a glossary. Add ?notour to the URL to skip the welcome card (e.g. for demos).
- v3.2: opening takeaway (main finding + recommendation, numbers computed live from the model) above the simulator.
