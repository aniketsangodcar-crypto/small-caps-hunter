"""python -m hunter.run [--minutes 200] [--limit N]   ->   site/data/*.json"""
from __future__ import annotations
import argparse, copy, hashlib, json, shutil, sys
from collections import Counter
from datetime import datetime

import yaml

from . import data, hunts, track
from .hunts import ok

SITE = data.ROOT / "site" / "data"


def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if hasattr(o, "strftime"): return o.strftime("%Y-%m-%d")
    if hasattr(o, "item"): o = o.item()
    if isinstance(o, float): return round(o, 2) if ok(o) else None
    return o


def publish(rows, small, left, C, results, ledger, r, info):
    if SITE.exists(): shutil.rmtree(SITE)
    (SITE / "s").mkdir(parents=True)
    dump = lambda p, o: p.write_text(json.dumps(clean(o), separators=(",", ":")))
    (sd, sp, sw), (gd, gp, gw), (bp, near, bw), (ts, tp, tw) = results
    S, G = ({x["symbol"]: x for x in d.to_dict("records")} if len(d) else {} for d in (sd, gd))
    lists = {"steady": sp, "growth": gp, "breakout": bp, "near": near, "titans": tp}
    main, tiny = {x["symbol"] for x in rows}, {x["symbol"]: x for x in small}
    rows = rows + [x for x in small if x["symbol"] not in main]
    stocks = []
    for x in rows:
        s, rec, a = x["symbol"], x["rec"], x["acc"]
        hits = [h for h in ("steady", "growth", "breakout", "titans") if s in lists[h]]
        qs, qp = x["sales_q"][:1], x["np_q"][:1]
        row = {"s": s, "n": x["name"], "i": x["industry"], "m": x["mcap"], "p": x["price"], "pe": rec["pe"], "roce": rec["roce"], "r6": x["ret6"], "hits": hits,
               "qs": (qs[0][1] / qs[0][2] - 1) * 100 if qs and qs[0][2] > 0 else None, "ss": S.get(s, {}).get("score"), "gs": G.get(s, {}).get("score"), "st": x["strength"], "r12": x["ret12"], "ps": tiny[s]["ps"] if s in tiny else None}
        if x["state"]: row |= {"b": x["state"], "lv": x["level"], "stop": x["stop"], "risk": x["risk"], "ab": x["above"], "vx": x.get("volume_x"), "on": x.get("broke_on")}
        stocks.append(row)
        w = C[s].dropna().iloc[::-5].iloc[::-1]
        dump(SITE / "s" / f"{s}.json", {"px": [list(w.index), list(w)], "years": rec["years"], "sales": rec["pl"]["sales"], "profit": rec["pl"]["net_profit"],
             "q": {"l": rec["q"]["labels"], "s": rec["q"]["sales"], "p": rec["q"]["net_profit"]}, "roe": rec["roe"], "de": a and a["de"], "fscore": a and a["fscore"], "ftests": a and a["ftests"],
             "peak": a and a["peak"], "cagr": a and a["sales_cagr3"], "promoter": next((v for v in reversed(rec["promoter"]) if ok(v)), None), "pledge": rec["pledge"],
             "from_high": x["from_high"], "read": rec["fetched"][:10], "parts": {"steady": S.get(s, {}).get("parts"), "growth": G.get(s, {}).get("parts")},
             "why": {"steady": sw.get(s), "growth": gw.get(s), "breakout": bw.get(s), "titans": tw.get(s, "too big for this list" if s not in tiny else None)} if s in main else
             dict.fromkeys(("steady", "growth", "breakout"), "smaller than this list covers") | {"titans": tw.get(s)}})
    dump(SITE / "latest.json", {**info, "lists": lists, "stocks": stocks, "left": Counter(left.values()), "rules": r,
         "scored": {"steady": len(sd), "growth": len(gd), "titans": len(ts)}, "ledger": {"lists": [{k: v for k, v in x.items() if k != "all"} for x in ledger["lists"]], "breakouts": ledger["breakouts"]}})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--minutes", type=float, default=200); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); r = yaml.safe_load((data.ROOT / "rules.yaml").read_text())
    s, led = data.session(), track.load()
    names = data.universe(s); print(f"NSE list: {len(names)} stocks")
    syms = sorted(names)[:a.limit or None]
    C, V = data.prices(set(syms) | track.symbols(led))
    C, V = data.latest_sessions(s, C, V)
    traded = (C * V).tail(60).median() / 1e7
    liquid = [x for x in syms if x in C and traded.get(x, 0) >= r["universe"]["min_daily_traded_cr"]]
    print(f"Latest session {C.index[-1].date()}; {len(liquid)} stocks trade enough")
    cache = data.load_cache(); data.refresh(s, cache, liquid, C, r, a.minutes)
    asm = data.surveillance(data.session()) if r["exclude"]["surveillance"] else None
    caps = {x: m for x in liquid if x in cache and (m := data.live_mcap(cache[x], C[x]))}
    rows, left = hunts.build_rows(cache, C, V, caps, r, asm or set())
    print(f"In range: {len(rows)} kept, left out {dict(Counter(left.values()))}")
    if len(rows) < r["data"]["min_scored"] and not a.limit: print("Too few stocks: nothing published"); return 1
    r2 = copy.deepcopy(r); r2["universe"] |= {k: r["titans"][k] for k in ("min_mcap_cr", "max_mcap_cr")}
    small, _ = hunts.build_rows(cache, C, V, caps, r2, asm or set())
    res = hunts.steady(rows, r), hunts.growth(rows, r), hunts.breakout(rows, r), hunts.titans(small, r)
    day, by = str(C.index[-1].date()), {x["symbol"]: x for x in rows}
    mark = hashlib.sha1((data.ROOT / "rules.yaml").read_bytes()).hexdigest()[:8]
    if not a.limit:
        track.add(led, str(datetime.now(data.IST).date()), {"steady": res[0][1], "growth": res[1][1]}, by,
                  [clean({"symbol": b, "session": day, "price": by[b]["price"], "level": by[b]["level"], "stop": by[b]["stop"]}) for b in res[2][0]], mark)
        track.add(led, str(datetime.now(data.IST).date()), {"titans": res[3][1]}, [x["symbol"] for x in small], [], mark)
        track.measure(led, C, r); track.save(clean(led))
    publish(rows, small, left, C, res, led, r, {"date": day, "made": datetime.now(data.IST).isoformat(timespec="minutes"), "surveillance": asm is not None,
            "nse": len(names), "liquid": len(liquid), "no_page": sum(x not in cache for x in liquid)})
    for n, (d, p, w) in zip(("steady", "growth"), res[:2]): print(n, len(d), "scored:", ", ".join(p[:10]), dict(Counter(w.values())))
    print("breakout:", res[2][0], "near:", res[2][1][:10])
    print("titans:", len(res[3][0]), "passed:", res[3][1], dict(Counter(res[3][2].values())))
    return 0


if __name__ == "__main__": sys.exit(main())
