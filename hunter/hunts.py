"""The three hunts. Pure calculation: no network, no dates taken from the clock."""
from __future__ import annotations
import math, re, statistics as st

import numpy as np
import pandas as pd

from .data import MONTHS

LENDERS = ("financial services", "bank", "finance", "insurance", "nbfc", "capital markets")


def ok(x): return x is not None and not (isinstance(x, float) and not math.isfinite(x))
def ratio(a, b): return a / b if ok(a) and ok(b) and b > 0 else None
def is_lender(rec): return rec["lender_layout"] or any(w in " ".join(rec["industry"]).lower() for w in LENDERS)
def rank(s): return s.astype(float).rank(pct=True).fillna(.5)


def yoy(rec, key):
    """Year-on-year change for each of the last quarters, newest first: [(label, now, a year ago)]."""
    v = {}
    for l, x in zip(rec["q"]["labels"], rec["q"][key]):
        m = re.match(r"([A-Z][a-z]{2}) (\d{4})", l)
        if m and ok(x): v[(int(m[2]), MONTHS[m[1]])] = (l, x)
    out = []
    for y, m in sorted(v, reverse=True):
        if (y - 1, m) not in v: break
        out.append((*v[(y, m)], v[(y - 1, m)][1]))
    return out


def accounts(rec, r):
    """Normal profit, F-score and balance-sheet facts from yearly accounts, or None if there is too little."""
    L, P, B, i = rec["years"], rec["pl"], rec["bs"], len(rec["years"]) - 1
    g = lambda k, j: P[k][j] if 0 <= j < len(P[k]) and ok(P[k][j]) else None
    M = {k: {a: b for a, b in zip(B["labels"], B[k]) if ok(b)} for k in B if k != "labels"}
    b = lambda k, j, d=None: M[k].get(L[j], d) if j >= 0 else None

    def eq(j): return b("equity", j) + b("reserves", j) if ok(b("equity", j)) and ok(b("reserves", j)) else None
    if i < r["min_years"] - 1 or not ok(g("net_profit", i)) or not (g("sales", i) or 0) > 0 or not (eq(i) or 0) > 0: return None
    span = range(max(0, i - r["max_years"] + 1), i + 1)
    margins = [m for j in span if ok(m := ratio(g("net_profit", j), g("sales", j)))]
    roes = [m for j in span if ok(m := ratio(g("net_profit", j), eq(j)))]
    cfo = [rec["cfo"].get(L[j]) for j in range(i - 2, i + 1)]
    if min(len(margins), len(roes)) < r["min_years"] or not all(map(ok, cfo)): return None
    np0 = g("net_profit", i)
    two = lambda f: (f(i - 1), f(i))
    up = lambda p: p[1] > p[0] if ok(p[0]) and ok(p[1]) else None
    lev = two(lambda j: ratio(b("debt", j, 0), b("assets", j)))
    shares = two(lambda j: ratio(g("net_profit", j), g("eps", j)))
    grew = [p[1] / p[0] - 1 for p in (two(lambda j: b("equity", j)), shares) if ok(p[0]) and ok(p[1]) and p[0] > 0]
    tests = {"Made a profit": np0 > 0, "Cash from operations": cfo[-1] > 0, "Cash exceeds profit": cfo[-1] > np0,
             "Return on assets up": up(two(lambda j: ratio(g("net_profit", j), b("assets", j)))),
             "Debt share not up": lev[1] <= lev[0] if ok(lev[0]) and ok(lev[1]) else None,
             "Short-term cover up": up(two(lambda j: ratio(b("other_assets", j), b("other_liab", j)))),
             "No new shares": min(grew) <= .02 if grew else None, "Operating margin up": up(two(lambda j: g("opm", j))),
             "Sales per asset up": up(two(lambda j: ratio(g("sales", j), b("assets", j))))}
    known = [v for v in tests.values() if v is not None]
    if len(known) < 7: return None
    s3, c3 = shares_at(rec, i - 3), shares_at(rec, i)
    return {"np": np0, "normal": min(np0, g("sales", i) * st.mean(margins), eq(i) * st.mean(roes)), "book": eq(i), "cfo3": sum(cfo),
            "de": (b("debt", i, 0) or 0) / eq(i), "fscore": sum(known), "ftests": tests,
            "peak": margins[-1] > st.mean(margins) + r["peak_sd"] * st.stdev(margins),
            "dilution": min((c3 / s3 - 1) * 100, (b("equity", i, 0) / b("equity", i - 3) - 1) * 100) if ok(s3) and ok(c3) and b("equity", i - 3) else None,
            "sales_cagr3": ((g("sales", i) / g("sales", i - 3)) ** (1 / 3) - 1) * 100 if (g("sales", i - 3) or 0) > 0 else None}


def shares_at(rec, j):
    P = rec["pl"]
    return ratio(P["net_profit"][j], P["eps"][j]) if 0 <= j < len(P["eps"]) and ok(P["net_profit"][j]) and P["net_profit"][j] > 0 else None


def price_facts(c, v, r):
    """Momentum, trend and breakout state from daily closes."""
    d = pd.DataFrame({"c": c, "v": v}).dropna(subset=["c"]); c, v = d["c"], d["v"].fillna(0)
    n = len(c); last = c.iloc[-1]
    f = {"price": last, "date": c.index[-1], "ret6": None, "adj6": None, "adj12": None, "ret12": None, "falling": None, "from_high": (last / c.tail(250).max() - 1) * 100, "state": None}
    if n >= 127:
        vol = c.pct_change().tail(250).std() * math.sqrt(21)
        f["ret6"] = (last / c.iloc[-127] - 1) * 100
        if vol > 0: f["adj6"] = (last / c.iloc[-127] - 1) / vol
        if n >= 253 and vol > 0: f["adj12"] = (c.iloc[-22] / c.iloc[-253] - 1) / vol      # 12 months, skipping the latest
    if n >= 253: f["ret12"] = (last / c.iloc[-253] - 1) * 100
    if n >= 200: f["falling"] = last < c.tail(200).mean()
    if n >= 222:
        ma = c.rolling(200).mean()
        trend = last > ma.iloc[-1] > ma.iloc[-22]
        for k in range(r["within_sessions"], 0, -1):                                        # earliest qualifying day
            t = n - k; level = c.iloc[t - r["base_sessions"]:t].max(); usual = v.iloc[t - 50:t].median()
            vx = v.iloc[t] / usual if usual > 0 else 0
            if c.iloc[t] > level and vx >= r["min_volume_x"]:
                if trend and level <= last <= level * (1 + r["max_above_level"] / 100):
                    f |= {"state": "broke", "level": level, "volume_x": vx, "broke_on": c.index[t], "above": (last / level - 1) * 100}
                break
        level = c.iloc[-r["base_sessions"] - 1:-1].max()
        if f["state"] is None and trend and level * (1 - r["near_level"] / 100) <= last <= level:
            f |= {"state": "near", "level": level, "above": (last / level - 1) * 100}
        if f["state"]:
            f["stop"] = max(c.tail(20).min(), last * (1 - r["max_stop"] / 100))
            if f["stop"] >= last: f["stop"] = last * (1 - r["max_stop"] / 100)
            f["risk"] = (1 - f["stop"] / last) * 100
    return f


def choose(d, n, cap):
    """Best n by score with a limit per industry."""
    out, seen = [], {}
    for s, i in zip(d["symbol"], d["industry"]):
        if seen.get(i, 0) < cap and len(out) < n: out.append(s); seen[i] = seen.get(i, 0) + 1
    return out


def steady(rows, r):
    x, why = r["steady"], {}
    keep = []
    for s in rows:
        a = s["acc"]
        reason = ("bank or lender" if s["lender"] else "under 5 years of full accounts" if not a else "loss last year" if a["np"] <= 0 else
                  "debt too high" if a["de"] > x["max_debt_to_equity"] else "negative cash flow over 3 years" if a["cfo3"] < 0 else
                  "weak accounts" if a["fscore"] < x["min_fscore"] else "under a year of prices" if not ok(s["adj12"]) else None)
        if reason: why[s["symbol"]] = reason; continue
        q = s["np_q"][0] if s["np_q"] else None
        keep.append({"symbol": s["symbol"], "industry": s["industry"], "ny": a["normal"] / s["mcap"], "cy": a["cfo3"] / s["mcap"], "by": a["book"] / s["mcap"],
                     "a6": s["adj6"], "a12": s["adj12"], "f": a["fscore"], "sur": (q[1] - q[2]) / s["mcap"] if q else None, "peak": a["peak"]})
    d = pd.DataFrame(keep)
    if d.empty: return d, [], why
    d["Value"] = (rank(d.ny) + rank(d.cy) + rank(d.by)) / 3
    d["Momentum"] = (rank(d.a6) + rank(d.a12)) / 2
    d["Accounts"] = (rank(d.f) + rank(d.sur)) / 2
    d.loc[d.peak, "Accounts"] = d.loc[d.peak, "Accounts"].clip(upper=.5)
    return finish(d, ["Value", "Momentum", "Accounts"], x) + (why,)


def growth(rows, r):
    x, why, keep = r["growth"], {}, []
    for s in rows:
        a, sq, nq, rec = s["acc"], s["sales_q"][:2], s["np_q"][:2], s["rec"]
        gr = st.mean((q[1] / q[2] - 1) * 100 for q in sq) if len(sq) == 2 and all(q[2] > 0 for q in sq) else None
        pbt, oi, ttm = (rec["ttm"].get("pbt") or rec["pl"]["pbt"][-1:] or [None]), rec["ttm"].get("other_income"), rec["ttm"].get("net_profit")
        pbt = pbt[0] if isinstance(pbt, list) else pbt
        hist = [v for v in rec["roce_hist"].values() if ok(v)]
        reason = ("bank or lender" if s["lender"] else "too few accounts" if not a or gr is None or len(nq) < 2 or not hist or not ok(rec["roce"]) else
                  "not profitable now" if a["np"] <= 0 or (ok(ttm) and ttm <= 0) or nq[0][1] <= 0 else "sales growing too slowly" if gr < x["min_quarter_sales_growth"] else
                  "low return on capital" if rec["roce"] < x["min_roce"] else "debt too high" if a["de"] > x["max_debt_to_equity"] else
                  "negative cash flow over 3 years" if a["cfo3"] < 0 else "many new shares issued" if (a["dilution"] or 0) > x["max_dilution_3y"] else
                  "profit leans on other income" if ok(oi) and ok(pbt) and pbt > 0 and oi / pbt * 100 > x["max_other_income_share"] else
                  "share price in a downtrend" if x["above_200_day_average"] and s["falling"] else None)
        if reason: why[s["symbol"]] = reason; continue
        keep.append({"symbol": s["symbol"], "industry": s["industry"], "g": gr, "pg": sum(q[1] - q[2] for q in nq) / max(sum(abs(q[2]) for q in nq), 1),
                     "c3": a["sales_cagr3"], "roce": rec["roce"], "dr": rec["roce"] - st.mean(hist[-4:-1] or hist),
                     "ey": (ttm if ok(ttm) else a["np"]) / s["mcap"]})
    d = pd.DataFrame(keep)
    if d.empty: return d, [], why
    d["Growing now"] = (rank(d.g) + rank(d.pg)) / 2
    d["Grew before"] = rank(d.c3)
    d["Return on capital"] = (rank(d.roce) + rank(d.dr)) / 2
    d["Price paid"] = rank(d.ey)
    return finish(d, ["Growing now", "Grew before", "Return on capital", "Price paid"], x) + (why,)


def titans(rows, r):
    """Tiny Titans: price-to-sales below 1, then the strongest 52-week price change."""
    x, why, keep = r["titans"], {}, []
    for s in rows:
        rec = s["rec"]; sales = rec["ttm"].get("sales"); sales = sales if ok(sales) else (rec["pl"]["sales"] or [None])[-1]
        s["ps"] = ratio(s["mcap"], sales)
        reason = ("no sales figure" if s["ps"] is None else "price-to-sales of 1 or more" if s["ps"] >= x["max_price_to_sales"] else
                  "under a year of prices" if not ok(s["ret12"]) else None)
        if reason: why[s["symbol"]] = reason
        else: keep.append(s)
    keep.sort(key=lambda s: (-s["ret12"], s["symbol"]))
    return [s["symbol"] for s in keep], [s["symbol"] for s in keep[:x["picks"]]], why


def finish(d, parts, x):
    d["score"] = d[parts].mean(axis=1) * 100
    d = d.sort_values(["score", "symbol"], ascending=[False, True]).reset_index(drop=True)
    d["parts"] = [{p: round(v * 100) for p, v in zip(parts, row)} for row in d[parts].to_numpy()]
    return d, choose(d, x["picks"], x["max_per_industry"])


def breakout(rows, r):
    x, why, keep = r["breakout"], {}, []
    for s in rows:
        ttm = s["rec"]["ttm"].get("net_profit"); ttm = ttm if ok(ttm) else (s["rec"]["pl"]["net_profit"] or [None])[-1]
        reason = ("no breakout setup" if not s["state"] else "loss-making" if not ok(ttm) or ttm <= 0 else
                  "weaker than most small caps" if not ok(s["strength"]) or s["strength"] < x["min_strength"] else None)
        if reason: why[s["symbol"]] = reason; continue
        keep.append(s)
    keep.sort(key=lambda s: (s["state"] != "broke", -s["strength"], s["symbol"]))
    return [s["symbol"] for s in keep if s["state"] == "broke"][:x["picks"]], [s["symbol"] for s in keep if s["state"] == "near"][:x["picks"]], why


def build_rows(cache, C, V, caps, r, blocked):
    """One dict per stock inside the size range and tradable; also why the others were left out."""
    u, rows, out = r["universe"], [], {}
    for s, m in caps.items():
        rec = cache[s]
        if not u["min_mcap_cr"] <= m <= u["max_mcap_cr"]: continue
        if C[s].last_valid_index() < C.index[-1] - pd.Timedelta(days=7): out[s] = "not trading"; continue
        if ok(rec["pledge"]) and rec["pledge"] > r["exclude"]["max_pledge_pct"]: out[s] = "promoter shares pledged"; continue
        if s in blocked: out[s] = "on an NSE surveillance list"; continue
        rows.append({"symbol": s, "name": rec["name"], "industry": (rec["industry"] or ["Unknown"])[-1], "mcap": m, "rec": rec, "lender": is_lender(rec),
                     "acc": accounts(rec, r["steady"]), "np_q": yoy(rec, "net_profit"), "sales_q": yoy(rec, "sales"), **price_facts(C[s], V[s], r["breakout"])})
    pr = pd.Series({x["symbol"]: x["ret6"] for x in rows}, dtype=float).rank(pct=True) * 100
    for x in rows: x["strength"] = float(pr[x["symbol"]]) if pd.notna(pr[x["symbol"]]) else None
    return rows, out
