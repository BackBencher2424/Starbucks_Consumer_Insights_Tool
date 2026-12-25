"""Read real survey responses for loss-aversion calibration.

Two layouts are accepted, so most survey tools work without reshaping:

1. Wide (Google Forms, Qualtrics, Typeform exports): one row per respondent, one column per offer.
   Each offer's column header states the amounts, e.g.
   "You lose $12 a year in free drinks but gain $20 in other perks. Accept?"
   The first dollar amount in the header is the loss, the second is the gain. Answers: Yes/No
   (also Accept/Reject, Y/N, 1/0, True/False). Other columns (timestamp, email, tier...) are ignored.

2. Long: one row per answer with columns respondent, loss, gain, accept.

Unanswered or unreadable answers are skipped and counted.
"""
from __future__ import annotations
import csv
import io
import re
import numpy as np

YES = {"yes", "y", "accept", "accepted", "1", "true", "agree"}
NO = {"no", "n", "reject", "rejected", "0", "false", "disagree", "decline"}
MONEY = re.compile(r"\$\s*(\d+(?:\.\d+)?)")
MAX_BYTES = 5_000_000


def _answer(v: str):
    v = (v or "").strip().lower()
    if v in YES or v.startswith("yes"):
        return True
    if v in NO or v.startswith("no"):
        return False
    return None


def parse(text: str) -> dict:
    if len(text.encode("utf-8", "ignore")) > MAX_BYTES:
        raise ValueError("File is larger than 5 MB.")
    text = text.lstrip("\ufeff")
    rows = list(csv.reader(io.StringIO(text)))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError("No responses found: the file needs a header row and at least one response.")
    head = [h.strip() for h in rows[0]]
    low = [h.lower() for h in head]
    x, y, a, g = [], [], [], []
    skipped = 0
    if {"loss", "gain", "accept"} <= set(low):
        il, ig, ia = low.index("loss"), low.index("gain"), low.index("accept")
        ir = low.index("respondent") if "respondent" in low else None
        ids = {}
        for k, r in enumerate(rows[1:]):
            try:
                ans = _answer(r[ia])
                xl, yg = float(str(r[il]).replace("$", "")), float(str(r[ig]).replace("$", ""))
            except (IndexError, ValueError):
                ans = None
            if ans is None:
                skipped += 1
                continue
            key = r[ir] if ir is not None and ir < len(r) else str(k)
            x.append(xl); y.append(yg); a.append(ans); g.append(ids.setdefault(key, len(ids)))
        layout, questions = "long", None
    else:
        offers = []
        for j, h in enumerate(head):
            amt = MONEY.findall(h)
            if len(amt) >= 2:
                offers.append((j, float(amt[0]), float(amt[1]), h))
        if not offers:
            raise ValueError("Couldn't find any offer questions. Put the loss and gain in each question's "
                             "header, like “You lose $12 … but gain $20 … Accept?”, or use the columns "
                             "respondent, loss, gain, accept.")
        for i, r in enumerate(rows[1:]):
            for j, xl, yg, _ in offers:
                ans = _answer(r[j]) if j < len(r) else None
                if ans is None:
                    skipped += 1
                    continue
                x.append(xl); y.append(yg); a.append(ans); g.append(i)
        layout, questions = "wide", [{"loss": o[1], "gain": o[2], "question": o[3][:140]} for o in offers]
    if not a:
        raise ValueError("No readable Yes/No answers found.")
    x, y, a, g = np.array(x), np.array(y), np.array(a, bool), np.array(g, int)
    if (x <= 0).any() or (y < 0).any():
        raise ValueError("Every offer needs a loss above $0 and a gain of $0 or more.")
    # Re-index respondents who answered at least one question
    _, g = np.unique(g, return_inverse=True)
    by_offer = {}
    for xl, yg, ans in zip(x, y, a):
        k = (float(xl), float(yg))
        n, s = by_offer.get(k, (0, 0))
        by_offer[k] = (n + 1, s + int(ans))
    return {"x": x, "y": y, "accept": a, "respondent": g, "layout": layout, "questions": questions,
            "n": int(g.max() + 1), "answers": int(a.size), "skipped": int(skipped),
            "offers": [{"loss": k[0], "gain": k[1], "answers": n, "accept_rate": s / n}
                       for k, (n, s) in sorted(by_offer.items())]}


# A recommended set of eight offers: losses and gains spread so that λ between ~1 and ~4 is identifiable.
TEMPLATE_OFFERS = [(10, 12), (10, 25), (10, 40), (20, 30), (20, 55), (30, 45), (30, 90), (40, 100)]


def template_csv() -> str:
    head = ["Timestamp", "Your tier"] + [
        f"You lose ${l} a year in free drinks but gain ${g} a year in other perks. Would you accept this change?"
        for l, g in TEMPLATE_OFFERS]
    rng = np.random.default_rng(0)
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(head)
    for i in range(6):
        lam = rng.uniform(1.6, 2.8)
        ans = ["Yes" if g**0.88 - lam * l**0.88 + rng.logistic(0, 3) > 0 else "No" for l, g in TEMPLATE_OFFERS]
        w.writerow([f"12/2{i}/2026 10:0{i}:00", ["Green", "Gold", "Reserve"][i % 3]] + ans)
    return out.getvalue()


def sheet_csv_url(url: str) -> str:
    """Turn a Google Sheets link into its CSV export link. Only Google Sheets hosts are allowed."""
    from urllib.parse import urlparse, parse_qs
    u = urlparse(url.strip())
    if u.scheme != "https" or u.hostname != "docs.google.com" or "/spreadsheets/" not in u.path:
        raise ValueError("Use a Google Sheets link (https://docs.google.com/spreadsheets/...).")
    if "/d/e/" in u.path:   # File > Share > Publish to web link
        base = u.path.split("/pub")[0]
        gid = parse_qs(u.query).get("gid", [None])[0]
        return f"https://docs.google.com{base}/pub?output=csv" + (f"&gid={gid}" if gid else "")
    m = re.search(r"/spreadsheets/d/([A-Za-z0-9_-]+)", u.path)
    if not m:
        raise ValueError("That doesn't look like a Google Sheets link.")
    gid = parse_qs(u.query).get("gid", [None])[0] or (re.search(r"gid=(\d+)", u.fragment or "") or [None, None])[1]
    return f"https://docs.google.com/spreadsheets/d/{m.group(1)}/export?format=csv" + (f"&gid={gid}" if gid else "")
