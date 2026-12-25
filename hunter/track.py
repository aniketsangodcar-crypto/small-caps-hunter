"""Paper track record. Lists are frozen when made and never edited; returns are worked out from later prices.

A list is dated the day it was made and bought at the first close AFTER that day, so nothing is bought at a price that was already known. Before costs.
"""
from __future__ import annotations
import json

import pandas as pd

from .data import ROOT

FILE = ROOT / "ledger" / "ledger.json"


def load(): return json.loads(FILE.read_text()) if FILE.exists() else {"lists": [], "breakouts": []}
def save(l): FILE.parent.mkdir(exist_ok=True); FILE.write_text(json.dumps(l, indent=1))


def symbols(l):
    return {s for x in l["lists"] if not x.get("closed") for s in x["all"]} | {b["symbol"] for b in l["breakouts"] if not b.get("closed")}


def growth_of(c, day, end=None):
    """1 + return from the first close after `day` to `end`. A stock that stops trading keeps its last price."""
    c = c.dropna(); c = c[c.index > pd.Timestamp(day)]
    if end is not None: c = c[c.index <= end]
    return float(c.iloc[-1] / c.iloc[0]) if len(c) else None


def average(C, syms, day, end=None):
    v = [x for s in syms if s in C and (x := growth_of(C[s], day, end)) is not None]
    return (sum(v) / len(v) - 1) * 100 if v else None


def add(l, day, picks, everyone, broke, rules=None):
    """One frozen list per hunt per calendar month, and each breakout once per 60 days."""
    done = {h for x in l["lists"] if x["date"][:7] == day[:7] for h in x["picks"]}
    if new := {h: p for h, p in picks.items() if h not in done}:
        l["lists"].append({"date": day, "picks": new, "all": sorted(everyone)} | ({"rules": rules} if rules else {}))
    for b in broke:
        if not any(o["symbol"] == b["symbol"] and (pd.Timestamp(day) - pd.Timestamp(o["date"])).days < 60 for o in l["breakouts"]):
            l["breakouts"].append({"date": day, **b})


def measure(l, C, r):
    t = r["track"]
    for x in l["lists"]:
        if x.get("closed"): continue
        end = pd.Timestamp(x["date"]) + pd.DateOffset(months=t["follow_months"])
        after = C.index[C.index > pd.Timestamp(x["date"])]
        if len(after) < 2: continue
        x["result"] = {h: average(C, p, x["date"], end) for h, p in x["picks"].items()} | {"All eligible": average(C, x["all"], x["date"], end)}
        x["missing"] = [s for s in {s for p in x["picks"].values() for s in p} if s not in C]
        x["to"] = str(min(C.index[-1], end).date()); x["closed"] = bool(C.index[-1] >= end)
        if x["closed"]: x.pop("all")
    by = {x["date"]: x for x in l["lists"]}
    for b in l["breakouts"]:
        if b.get("closed") or b["symbol"] not in C: continue
        c = C[b["symbol"]].dropna(); then = c[c.index <= pd.Timestamp(b["session"])]; c = c[c.index > pd.Timestamp(b["date"])]
        if len(c) < 2 or not len(then): continue
        scale = then.iloc[-1] / b["price"]                               # later splits change adjusted prices
        c = c.iloc[:t["breakout_sessions"] + 1]; hit = c.iloc[1:][c.iloc[1:] < b["stop"] * scale]
        b["closed"] = bool(len(hit) or len(c) > t["breakout_sessions"])
        out = hit.index[0] if len(hit) else c.index[-1]
        b |= {"result": float(c[out] / c.iloc[0] - 1) * 100, "to": str(out.date()), "how": "stop" if len(hit) else "60 sessions" if b["closed"] else "open"}
        base = next((by[d]["all"] for d in sorted(by, reverse=True) if "all" in by[d]), [])
        b["average"] = average(C, base, b["date"], out)
