"""Calibrating loss aversion from a (simulated) member survey.

Design: each respondent answers J choice questions of the form
  "Your Rewards change: you lose $x a year in free drinks but gain $y in other perks. Accept?"
Choice model: P(accept) = logistic((v(y) - λ·x^α) / τ), with v(y) = y^α.
We estimate (λ, τ) by maximum likelihood with α held at its published value: in yes/no data α and the
noise scale τ trade off against each other and are poorly identified jointly, so α is fixed (a common choice). With real survey answers the same estimator applies;
here answers are simulated from known 'true' values so the recovery can be checked.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit


def simulate_survey(n: int = 300, questions: int = 8, lam: float = 2.25, alpha: float = 0.88,
                    tau: float = 4.0, heterogeneity: float = 0.3, seed: int = 3) -> dict:
    rng = np.random.default_rng(seed)
    lam_i = lam * np.exp(rng.normal(0, heterogeneity, n) - heterogeneity**2 / 2)
    x = rng.uniform(2, 40, (n, questions))       # yearly loss shown
    y = rng.uniform(1, 80, (n, questions))       # yearly gain shown
    u = y**alpha - lam_i[:, None] * x**alpha
    accept = rng.random((n, questions)) < expit(u / tau)
    return {"x": x.ravel(), "y": y.ravel(), "accept": accept.ravel(), "n": n, "questions": questions,
            "respondent": np.repeat(np.arange(n), questions)}


def _nll(theta, x, y, a, alpha):
    lam, tau = np.exp(theta)
    z = (y**alpha - lam * x**alpha) / tau
    return -(np.sum(log_expit(z[a])) + np.sum(log_expit(-z[~a])))


def _hessian(f, t, h=1e-4):
    k = len(t); H = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            e_i, e_j = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = (f(t + e_i + e_j) - f(t + e_i - e_j) - f(t - e_i + e_j) + f(t - e_i - e_j)) / (4 * h * h)
    return H


def fit(data: dict, alpha: float = 0.88) -> dict:
    x, y, a = data["x"], data["y"], data["accept"].astype(bool)
    f = lambda t: _nll(t, x, y, a, alpha)
    r = minimize(f, np.log([2.0, 1.0]), method="L-BFGS-B",
                 bounds=[(np.log(0.3), np.log(8)), (np.log(0.05), np.log(50))])
    t = r.x
    Hinv = np.linalg.pinv(_hessian(f, t))
    # Cluster-robust (sandwich) covariance: each respondent's 8 answers are not independent.
    lam, tau = np.exp(t)
    z = (y**alpha - lam * x**alpha) / tau
    resid = a - expit(z)
    scores = np.column_stack([resid * (-lam * x**alpha / tau), resid * (-z)])
    g = data.get("respondent", np.arange(len(x)))
    S = np.zeros((g.max() + 1, 2))
    np.add.at(S, g, scores)
    cov = Hinv @ (S.T @ S) @ Hinv
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    est = np.exp(t)
    ci = lambda i: [float(np.exp(t[i] - 1.96 * se[i])), float(np.exp(t[i] + 1.96 * se[i]))]
    grid = np.linspace(max(0.5, est[0] * 0.4), est[0] * 1.8, 60)
    ll = [-_nll(np.array([np.log(g), t[1]]), x, y, a, alpha) for g in grid]
    return {"lam": float(est[0]), "alpha": float(alpha), "tau": float(est[1]),
            "lam_ci": ci(0), "loglik": float(-r.fun),
            "accept_rate": float(a.mean()), "observations": int(a.size),
            "profile": {"lam": grid.tolist(), "loglik": [float(v) for v in ll]}}


def power(sizes=(50, 100, 200, 400, 800), reps: int = 4, **kw) -> list[dict]:
    """How the 95% CI width for λ shrinks with survey size (averaged over a few simulated surveys)."""
    out = []
    for n in sizes:
        w = []
        for r in range(reps):
            fz = fit(simulate_survey(n=n, seed=100 + r, **kw), alpha=kw.get("alpha", 0.88))
            w.append(fz["lam_ci"][1] - fz["lam_ci"][0])
        out.append({"n": int(n), "ci_width": float(np.mean(w))})
    return out
