"""Tiny Titans India on past data, including companies that later stopped trading.

  python -m backtest.run      needs about two hours the first time (3,900 NSE daily files + company pages), then minutes

Point-in-time rules
  * prices and turnover: NSE's daily files, adjusted for bonuses, splits and consolidations. Dividends are left out everywhere.
  * sales: the latest financial year that ended at least 3 months before the list was made.
  * shares: today's share count scaled back by reported equity capital, corrected for bonuses.
  * lists are made at a month-end close and bought at the NEXT session's close.
Settings come from rules.yaml, fixed before the first run.
"""
from __future__ import annotations
import gzip, json, math, pickle, re, sys, time, urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

from hunter import data

ROOT, KEEP = data.ROOT, data.ROOT / "cache" / "bt"
R = yaml.safe_load((ROOT / "rules.yaml").read_text())
START, COST, LAG, STALE = "2010-11-15", .005, 3, 18                      # cost per side; months before a year's sales are used; oldest usable year
OUT = ROOT / "site" / "backtest.json"


RENAMED = {"PHILIPCARB": "PCBL", "BURGERKING": "RBA", "RUCHISOYA": "PATANJALI", "WABCOINDIA": "ZFCVINDIA", "SHRIRAMEPC": "SEPC", "PDSMFL": "PDSL", "GULFOILCOR": "GOCLCORP"}
FUNDS = r"GOLD|SILV|NIFTY|NIF|SENSEX|BETA|CASE|^MO(?!NNET)|^HDFC|^ICICI|^SBI|^GROWW|^MID|^SMALL|^LOWVOL|^TOP|^NEXT50|ADD$|360$|^MAHK|^MAFANG|^MAKEINDIA|^MASPTOP|^(ALPHA|CHEMICAL|DEFENCE|ENERGY|EVINDIA|IT|METAL|PSUBANK|SML100)$"


def keep(name, make):
    f = KEEP / f"{name}.pkl.gz"
    if f.exists(): return pickle.load(gzip.open(f, "rb"))
    x = make(); KEEP.mkdir(parents=True, exist_ok=True)
    with gzip.open(f, "wb", compresslevel=3) as h: pickle.dump(x, h)
    return x


# ------------------------------------------------------------------ prices
def day_file(d):
    import io, zipfile
    s = data.session(); u = f"{d:%d}{d:%b}{d:%Y}".upper()
    old = f"https://nsearchives.nseindia.com/content/historical/EQUITIES/{d:%Y}/{f'{d:%b}'.upper()}/cm{u}bhav.csv.zip"
    new = f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    for _ in range(4):
        r = data.get(s, new if d >= pd.Timestamp("2024-07-08") else old, tries=2)
        if r is not None and r.status_code == 404: return d, None
        if r is not None and r.ok and r.content.startswith(b"PK"): break
        time.sleep(5)
    else: return d, "failed"
    z = zipfile.ZipFile(io.BytesIO(r.content)); t = pd.read_csv(z.open(z.namelist()[0])); t.columns = [c.strip() for c in t.columns]
    t = t.rename(columns={"TckrSymb": "SYMBOL", "SctySrs": "SERIES", "ClsPric": "CLOSE", "TtlTrfVal": "TOTTRDVAL"})
    t["SERIES"] = t["SERIES"].astype(str).str.strip(); t = t[t["SERIES"].isin(["EQ", "BE", "BZ"])]
    t = t.assign(o=t["SERIES"].map({"EQ": 0, "BE": 1, "BZ": 2})).sort_values("o").drop_duplicates("SYMBOL")
    return d, (t["SYMBOL"].str.strip().tolist(), t["CLOSE"].to_numpy("f4"), (t["TOTTRDVAL"] / 1e7).to_numpy("f4"))


def raw_prices():
    days = pd.bdate_range(START, pd.Timestamp.now().normalize()); got, bad = {}, []
    with ThreadPoolExecutor(4) as ex:
        for n, (d, x) in enumerate(ex.map(day_file, days), 1):
            if x == "failed": bad.append(str(d.date()))
            elif x: got[d] = x
            if n % 250 == 0: print(f"  daily files {n}/{len(days)}, {len(got)} sessions, {len(bad)} failed", flush=True)
    print("Sessions", len(got), "failed", bad)
    if len(bad) > 20: raise SystemExit("Too many NSE files missing")
    return got


def all_actions():
    out, n = [], data.nse_session()
    for m in pd.date_range(START, pd.Timestamp.now(), freq="MS"):
        for k in range(4):
            try: out += data.actions(n, m, m + pd.offsets.MonthEnd(0)); break
            except Exception: time.sleep(5 * (k + 1)); n = data.nse_session()
        else: raise SystemExit(f"No corporate actions for {m:%b %Y}")
        time.sleep(.5)
    print("Corporate actions:", len(out)); return sorted(set(out), key=lambda x: (x[1], x[0]))


def renames():
    import io
    t = data.get(data.session(), "https://nsearchives.nseindia.com/content/equities/symbolchange.csv").text
    ch = {}
    for l in t.splitlines()[1:]:
        p = [x.strip() for x in l.rsplit(",", 3)]
        try: ch.setdefault(p[1], []).append((pd.to_datetime(p[3], format="%d-%b-%Y"), p[2], p[0]))
        except Exception: pass
    return {k: sorted(v) for k, v in ch.items()}


def latest_name(ch):
    def f(sym, d):
        for _ in range(10):
            nxt = next(((e, new) for e, new, _ in ch.get(sym, []) if e > d and new != sym), None)
            if not nxt: return sym
            d, sym = nxt
        return sym
    return f


def panel(got, acts, name):
    """Raw closes and turnover per company (under its latest symbol), plus split-adjusted closes."""
    days = sorted(got); C, T = {}, {}
    memo = {}
    for i, d in enumerate(days):
        for s, c, v in zip(*got[d]):
            key = memo.get((s, d.year, d.month)) or name(s, d)
            if (s, d.year, d.month) not in memo and name(s, pd.Timestamp(d.year, d.month, 1)) == name(s, pd.Timestamp(d.year, d.month, 1) + pd.offsets.MonthEnd(0)): memo[(s, d.year, d.month)] = key
            if key not in C: C[key] = np.full(len(days), np.nan, "f4"); T[key] = np.zeros(len(days), "f4")
            if v >= T[key][i]: C[key][i], T[key][i] = c, v
    ix = pd.DatetimeIndex(days); mult, soft, spun, payout = {}, {}, {}, {}
    for s, d, subject, _ in acts:
        k, m = name(s, d), data.multiple(subject); i = ix.searchsorted(d)
        if m != 1: mult.setdefault(k, {}); mult[k][i] = mult[k].get(i, 1) * m
        if re.search("demerger|arrangement|spin|capital reduction|reduction of capital|amalgam|rights", subject.lower()): soft.setdefault(k, []).append(i)
        if re.search("demerger|scheme of arrangement|spin", subject.lower()): spun.setdefault(k, set()).add(i)
        for v in re.findall(r"dividend[^0-9]{0,15}(\d+(?:\.\d+)?)\s*(?:/-)?\s*per", subject.lower()): payout.setdefault(k, []).append((i, float(v)))
    A, note, seen, by = {}, Counter(), {}, {}
    for s, d, subject, _ in acts: by.setdefault(name(s, d), []).append((ix.searchsorted(d), subject))
    for k, c in C.items():
        on = np.flatnonzero(~np.isnan(c)); f = np.ones(len(on)); todo = dict(mult.get(k, {}))
        for j in range(1, len(on)):
            i, r = on[j], c[on[j]] / c[on[j - 1]]
            due = [x for x in todo if on[j - 1] < x <= i]; m = math.prod(todo.pop(x) for x in due) if due else 1
            if data.explained(r, m): f[j] = m; note["bonus or split applied"] += 1
            elif m != 1: note["bonus or split already in price or not visible"] += 1
            elif max(c[on[j]], c[on[j - 1]]) < 1: pass                                     # 5 and 10 paise prices: leave as they are
            elif r < .9 and i in spun.get(k, ()): f[j] = 1 / r; note["demerger day, treated as no change"] += 1
            elif r < .62 and any(on[j - 1] < x <= i and v > .25 * c[on[j - 1]] for x, v in payout.get(k, [])): f[j] = 1 / r; note["very large dividend, treated as no change"] += 1
            elif r < .62 or r > 1.9:
                near = next((q for q in (2, 3, 4, 5, 10, 1.5, 20) if abs(r * q - 1) < .12), None)
                if r > 1.9 or any(abs(x - i) <= 3 for x in soft.get(k, [])): f[j] = 1 / r; note["jump from restructuring, treated as no change"] += 1; tell = "restructure"
                elif near and i - on[j - 1] < 5: f[j] = near; note["unlisted split assumed"] += 1; tell = "assumed"
                else: note["large one-day fall kept as a loss"] += 1; tell = "loss"
                seen.setdefault(tell, []).append((k, str(days[i].date()), round(float(c[on[j - 1]]), 2), round(float(c[i]), 2), int(i - on[j - 1]), [t for q, t in by.get(k, []) if abs(q - i) <= 5][:2]))
        back = np.append(np.cumprod(f[::-1])[::-1][1:], 1)                                # shares multiplied after each day
        a = np.full(len(days), np.nan); a[on] = c[on] / back; A[k] = a
    for t, v in seen.items():
        print("SAMPLE", t, len(v)); [print("    ", z) for z in v[::max(1, len(v) // 45)]]
    print("Adjustments:", dict(note)); keys = sorted(C)
    F = lambda D: pd.DataFrame({k: D[k] for k in keys}, index=ix)
    return F(C), F(T), F(A), dict(note)


# ------------------------------------------------------------------ company pages
def find_page(s, sym, names):
    rec = data.fetch_company(s, sym)
    if rec: return rec
    for nm in names.get(sym, [])[-2:]:
        q = re.sub(r"\b(limited|ltd\.?|\(india\))\b", "", nm, flags=re.I).strip()
        r = data.get(s, "https://www.screener.in/api/company/search/?q=" + urllib.parse.quote(q))
        try: hit = [h for h in r.json() if h.get("url") and h["name"].lower()[:8] == nm.lower()[:8]]
        except Exception: hit = []
        for h in hit[:1]:
            r = data.get(s, "https://www.screener.in" + h["url"])
            if r is not None and r.ok and (rec := data.parse(r.text, sym)): return rec
        time.sleep(1)
    return None


def pages(wanted, acts, name):
    live, f = data.load_cache(), KEEP / "pages.json.gz"
    P = json.loads(gzip.open(f, "rt").read()) if f.exists() else {}
    names = {}
    for sym, d, _, nm in acts:
        if nm and nm not in names.setdefault(name(sym, d), []): names[name(sym, d)].append(nm)
    todo = [k for k in wanted if k not in live and k not in P]; print(f"Company pages: {len(wanted)} wanted, {len(todo)} to fetch")
    s = data.session()
    for n, k in enumerate(todo, 1):
        P[k] = find_page(s, k, names); time.sleep(1.3)
        if n % 100 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}, not found {sum(v is None for v in P.values())}", flush=True)
            with gzip.open(f, "wt") as h: json.dump(P, h)
    return {k: v for k in wanted if (v := live.get(k) or P.get(k))}


def year_end(label):
    m = re.match(r"([A-Z][a-z]{2}) (\d{4})\D*?(\d{1,2})m\b|([A-Z][a-z]{2}) (\d{4})", re.sub(r"\s+", " ", label))
    if not m: m = re.match(r"([A-Z][a-z]{2}) (\d{4})(\d{1,2})m", label)
    if not m: return None, None
    g = [x for x in m.groups() if x]; return pd.Timestamp(int(g[1]), data.MONTHS[g[0]], 1) + pd.offsets.MonthEnd(0), int(g[2]) if len(g) > 2 else 12


def facts(rec, A, C, acts_by):
    """[(usable from, year end, yearly sales, share count on today's basis)] for one company."""
    a = A.dropna(); last = a.iloc[-1]
    if rec.get("mcap") and rec.get("price"): now = rec["mcap"] / rec["price"]              # crore shares
    else: now = None
    cap = dict(zip(rec["bs"]["labels"], rec["bs"]["equity"])); out = []; newest = [v for v in rec["bs"]["equity"] if v]
    latest = max([y for l, v in cap.items() if v and (y := year_end(l)[0]) is not None], default=pd.Timestamp.max)
    for j, l in enumerate(rec["years"]):
        e, months = year_end(l); s = rec["pl"]["sales"][j] if j < len(rec["pl"]["sales"]) else None
        if e is None: continue
        eps = rec["pl"]["eps"][j] if j < len(rec["pl"]["eps"]) else None; np_ = rec["pl"]["net_profit"][j] if j < len(rec["pl"]["net_profit"]) else None
        q = cap.get(l); sh = None
        if now and q and newest and newest[-1] >= 3 and q >= 3:
            sh = now * q * math.prod(m for d, m in acts_by if e < d <= latest) / newest[-1]
        elif eps and np_ and abs(eps) >= .5 and abs(np_) >= 1 and np_ / eps > 0: sh = np_ / eps
        elif now: sh = now
        out.append((e + pd.DateOffset(months=LAG), e, s * 12 / months if s else None, sh))
    return sorted(out, key=lambda x: x[0]), last


# ------------------------------------------------------------------ the test
def monthly_tables(C, T, A, recs, acts, name):
    ix, x = C.index, R["titans"]; u = R["universe"]
    form = [g.iloc[-1] for _, g in pd.Series(ix, ix).groupby([ix.year, ix.month]) if g.iloc[-1] < ix[-1]]
    form = [d for d in form if ix.get_loc(d) >= 252]
    bon = {}
    for s, d, subject, _ in acts:
        b = data.multiple(re.sub(r"(?i)(face value|fv)?\s*(split|splt|spl\b|sub-?\s*division|consolidation).*", "", subject))
        if b != 1: bon.setdefault(name(s, d), []).append((d, b))
    F = {k: facts(v, A[k], C[k], bon.get(k, [])) for k, v in recs.items() if k in A}
    Av, Tv, cols = A.to_numpy(), T.to_numpy(), list(A.columns); pos = {k: i for i, k in enumerate(cols)}
    filled = A.ffill().to_numpy(); rows = []
    for d in form:
        i = ix.get_loc(d); liquid = np.median(Tv[i - 59:i + 1], axis=0) >= u["min_daily_traded_cr"]
        history = (~np.isnan(Av[i - 252:i + 1])).sum(axis=0) >= 200
        for j in np.flatnonzero(liquid & history & ~np.isnan(Av[i])):
            k = cols[j]; r = {"d": d, "s": k, "mom": Av[i, j] / filled[i - 252, j] - 1 if filled[i - 252, j] > 0 else np.nan}
            if k in F and F[k][0]:
                L, last = F[k]; past = [z for z in L if z[0] <= d]
                sh = next((z[3] for z in reversed(past) if z[3]), None) or next((z[3] for z in L if z[3]), None)   # before the first accounts: earliest count
                r["mcap"] = sh * Av[i, j] if sh else np.nan
                if past and past[-1][2] and past[-1][1] >= d - pd.DateOffset(months=STALE) and past[-1][3]: r["ps"] = r["mcap"] / past[-1][2]
            rows.append(r)
    return pd.DataFrame(rows), form, filled, pos, ix


def simulate(picks, form, filled, pos, ix, Av, every=1, dead=0.0, cost=COST):
    """Equal weight, bought and sold at the close after each list date. Returns monthly gross and net returns."""
    out, w, contrib, turn, gone = [], {}, Counter(), [], 0
    for n, d in enumerate(form[:-1]):
        a, b = min(ix.get_loc(d) + 1, len(ix) - 1), min(ix.get_loc(form[n + 1]) + 1, len(ix) - 1)
        fee = 0
        if n % every == 0 or not w:
            p = [s for s in picks.get(d, []) if s in pos]; new = {s: 1 / len(p) for s in p} if p else {}
            t = sum(abs(new.get(s, 0) - w.get(s, 0)) for s in set(new) | set(w)); fee = t * cost; turn.append(t / 2); w = new
        if not w: out.append((form[n + 1], 0., 0.)); continue
        g = {}
        for s in w:
            j = pos[s]; g[s] = filled[b, j] / filled[a, j]
            if np.isnan(Av[b:b + 60, j]).all() and b + 60 < len(ix): gone += 1; g[s] *= 1 - dead
        r = sum(w[s] * (g[s] - 1) for s in w)
        for s in w: contrib[s] += w[s] * (g[s] - 1)
        out.append((form[n + 1], r, (1 + r) * (1 - fee) - 1)); w = {s: w[s] * g[s] / (1 + r) for s in w}
    f = pd.DataFrame(out, columns=["d", "gross", "net"]).set_index("d"); f.attrs = {"turn": float(np.mean(turn)) if turn else 0, "contrib": contrib, "gone": gone}
    return f


def stats(r):
    v = (1 + r).cumprod(); y = len(r) / 12; twelve = v / v.shift(12).fillna(1) - 1 if len(v) > 12 else v * np.nan
    top = np.append(1, v)
    return {"years": round(y, 1), "cagr": (v.iloc[-1] ** (1 / y) - 1) * 100, "times": v.iloc[-1], "worst_fall": ((top / np.maximum.accumulate(top)) - 1).min() * 100,
            "worst_12m": twelve.iloc[11:].min() * 100, "vol": r.std() * math.sqrt(12) * 100}


def main():
    ch = keep("renames", renames)
    for a, b in RENAMED.items():
        if a not in ch: ch[a] = [(pd.Timestamp("2099-01-01"), b, "")]
        else: print("rename already listed:", a, ch[a])
    name = latest_name(ch); acts = keep("actions", all_actions); got = keep("raw", raw_prices)
    C, T, A, note = panel(got, acts, name); print("Panel", A.shape, A.index[0].date(), A.index[-1].date())
    ends = [g.iloc[-1] for _, g in pd.Series(A.index, A.index).groupby([A.index.year, A.index.month])]
    med = T.rolling(60).median().loc[ends]; wanted = sorted(med.columns[(med >= R["universe"]["min_daily_traded_cr"]).any()])
    nse = set(keep("nse", lambda: data.universe(data.session()))); wanted = [w for w in wanted if not re.search(r"(BEES|ETF|IETF|LIQUID)|-RE\d*$", w)]
    recs = pages(wanted, acts, name); wanted = [w for w in wanted if w in recs or not re.search(FUNDS, w)]; lost = [w for w in wanted if w not in recs]; dead = [w for w in wanted if w not in nse]
    print(f"Ever tradable: {len(wanted)}; no longer on NSE: {len(dead)}; no accounts found: {len(lost)}: {lost}")
    M, form, filled, pos, ix = monthly_tables(C, T, A, recs, acts, name); Av = A.to_numpy(); x = R["titans"]

    # checks against outside figures
    now = ix[-1]; e = [(k, facts(recs[k], A[k], C[k], [])[0][-1][3] * A[k].dropna().iloc[-1] / recs[k]["mcap"]) for k in recs if k in A and k in nse and recs[k].get("mcap") and recs[k]["years"] and facts(recs[k], A[k], C[k], [])[0] and facts(recs[k], A[k], C[k], [])[0][-1][3]]
    q = pd.Series(dict(e)); print("Size check, ours / Screener's today:", q.quantile([.05, .25, .5, .75, .95]).round(2).tolist())
    import yfinance as yf
    rng = np.random.default_rng(5); live = [k for k in recs if k in nse and k in A]; some = sorted(rng.choice(live, min(250, len(live)), replace=False)); Y = yf.download([k + ".NS" for k in some], start="2011-01-01", auto_adjust=False, progress=False)["Close"]
    Y.index = pd.to_datetime(Y.index).tz_localize(None); Y = Y.rename(columns=lambda c: c[:-3]); mine, theirs = [], []
    for k in some:
        if k not in Y: continue
        z = pd.concat([A[k], Y[k]], axis=1, sort=True).dropna(); z = z.iloc[::-252].iloc[::-1]
        if len(z) > 2: g = z / z.shift(1); mine += g.iloc[1:, 0].tolist(); theirs += g.iloc[1:, 1].tolist()
    ratio = np.array(mine) / np.array(theirs); agree = float((abs(ratio - 1) < .05).mean()) * 100; print(f"One-year returns agreeing with Yahoo within 5%: {agree:.1f}% of {len(ratio)}")

    size = M[(M.mcap >= x["min_mcap_cr"]) & (M.mcap <= x["max_mcap_cr"])]; known = size[size.ps.notna()]; first = pd.Timestamp("2015-06-30")
    known = known[known.d >= first]; cheap = known[known.ps < x["max_price_to_sales"]]
    top = lambda t: {d: g.nlargest(x["picks"], "mom").s.tolist() for d, g in t.groupby("d")}; every = lambda t: {d: g.s.tolist() for d, g in t.groupby("d")}
    late = [d for d in form if d >= first]
    print("Per month: in size range", size.groupby("d").size().describe()[["min", "50%", "max"]].tolist(), "with sales", known.groupby("d").size().describe()[["min", "50%", "max"]].tolist(), "cheap", cheap.groupby("d").size().describe()[["min", "50%", "max"]].tolist())
    sim = lambda p, f, **k: simulate(p, f, filled, pos, ix, Av, **k)
    S = {"titans": sim(top(cheap), late), "titans_yearly": sim(top(cheap), late, every=12), "titans_dead50": sim(top(cheap), late, dead=.5), "momentum": sim(top(known), late), "cheap_all": sim(every(cheap), late), "small_all": sim(every(known), late),
         "long_momentum": sim(top(size), form), "long_all": sim(every(size), form)}
    bench = {}
    for n, t in {"Nifty 50": "^NSEI", "Nifty 500": "^CRSLDX", "Nifty Smallcap 250": "NIFTYSMLCAP250.NS"}.items():
        b = yf.download(t, start="2010-11-01", auto_adjust=False, progress=False)["Close"].squeeze().dropna(); b.index = pd.to_datetime(b.index).tz_localize(None); b = b.reindex(ix.union(b.index)).ffill().reindex(ix)
        v = pd.Series([b.iloc[min(ix.get_loc(d) + 1, len(ix) - 1)] for d in form], form); bench[n] = v.pct_change().iloc[1:]
        print(n, "biggest monthly moves", bench[n].min().round(3), bench[n].max().round(3))
    res = {"made": str(now.date()), "rules": x | {"min_daily_traded_cr": R["universe"]["min_daily_traded_cr"]}, "cost_per_side": COST * 100, "from": str(late[0].date()), "long_from": str(form[0].date()), "to": str(form[-1].date()),
           "coverage": {"tradable": len(wanted), "left_nse": len(dead), "left_nse_with_accounts": len([d for d in dead if d in recs]), "no_accounts": len(lost), "yahoo_agree": round(agree, 1)}, "adjustments": note, "runs": {}, "bench": {}}
    for k, f in S.items():
        res["runs"][k] = {"gross": stats(f.gross), "net": stats(f.net), "turnover": f.attrs["turn"] * 100, "stopped_trading": f.attrs["gone"], "yearly": {str(y): ((1 + g).prod() - 1) * 100 for y, g in f.net.groupby(f.index.year)}}
    for n, b in bench.items(): res["bench"][n] = {"short": stats(b[b.index > late[0]]), "long": stats(b), "yearly": {str(y): ((1 + g).prod() - 1) * 100 for y, g in b.groupby(b.index.year)}}
    t, a = S["titans"], S["small_all"]; ex = t.net - a.gross; roll = ((1 + t.net).rolling(36).apply(np.prod) > (1 + a.gross).rolling(36).apply(np.prod)).iloc[35:]
    half = len(ex) // 2; c = t.attrs["contrib"]; best = [k for k, _ in c.most_common(10)]
    res["tests"] = {"excess_per_year": ex.mean() * 1200, "t": ex.mean() / ex.std() * math.sqrt(len(ex)), "beat_3y": float(roll.mean()) * 100,
                    "halves": [[stats(v.iloc[p])["cagr"] for v in (t.net, a.gross)] for p in (slice(0, half), slice(half, None))],
                    "best": [[k, recs[k]["name"], round(v * 100, 1)] for k, v in c.most_common(10)], "worst": [[k, recs[k]["name"], round(v * 100, 1)] for k, v in c.most_common()[:-6:-1]],
                    "without_best10": stats(sim(top(cheap[~cheap.s.isin(best)]), late).net)["cagr"]}
    res["tests"]["net_at_1pct"] = stats(sim(top(cheap), late, cost=.01).net)["cagr"]
    span = late[11]; cut = lambda f: stats(f.net[f.index > span])                              # yearly version started in each of the 12 months, same period
    tr = [cut(sim(top(cheap), late[o:], every=12)) for o in range(12)]; cg = sorted(z["cagr"] for z in tr)
    res["tests"]["yearly_starts"] = {"from": str(span.date()), "low": cg[0], "middle": float(np.median(cg)), "high": cg[-1], "monthly_same_period": cut(t)["cagr"], "small_all_same_period": stats(a.gross[a.index > span])["cagr"], "by_month": {late[o].strftime("%b"): z["cagr"] for o, z in enumerate(tr)}}
    pr = np.random.default_rng(7); G = {d: g.s.to_numpy() for d, g in known.groupby("d")}
    rand = [stats(sim({d: pr.choice(v, min(25, len(v)), replace=False).tolist() for d, v in G.items()}, late).gross)["cagr"] for _ in range(300)]
    res["tests"]["random_gross_cagr"] = {str(q): float(np.percentile(rand, q)) for q in (5, 50, 95)}; res["tests"]["beats_random"] = float((np.array(rand) < stats(t.gross)["cagr"]).mean()) * 100
    v = lambda s: [round(z, 3) for z in np.append(1, (1 + s).cumprod())]
    res["curve"] = {"d": [str(d.date()) for d in late], "titans": v(t.net), "small_all": v(a.gross), "n500": v(bench["Nifty 500"][bench["Nifty 500"].index > late[0]])}
    nxt = top(cheap)[late[-1]]; res["last_list"] = nxt
    from hunter.run import clean
    OUT.write_text(json.dumps(clean(res), separators=(",", ":")))
    show = clean({k: v for k, v in res.items() if k != "curve"}); print("RESULT", json.dumps(show, indent=None))
    # a sample to check by hand
    z = cheap[cheap.s.isin(["UFLEX", "NILKAMAL", "DBOL"]) & (cheap.d.dt.month == 6)]; print(z.to_string())


if __name__ == "__main__": main()
