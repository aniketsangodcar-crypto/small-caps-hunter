"""Everything that touches the network. Nothing here is shared with any other repo."""
from __future__ import annotations
import gzip, io, json, math, re, time, zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "companies.json.gz"
IST = timezone(timedelta(hours=5, minutes=30))
MONTHS = {m: i for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


def session():
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    return s


def get(s, url, tries=3, **kw):
    for n in range(tries):
        try:
            r = s.get(url, timeout=30, **kw)
        except requests.RequestException as e:
            print(f"  {url}: {type(e).__name__}"); time.sleep(3 * (n + 1)); continue
        if r.status_code != 429: return r
        time.sleep(30 * (n + 1))
    return None


def universe(s):
    for n in range(5):
        r = get(s, "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv")
        if r is not None and r.ok: break
        time.sleep(15 * (n + 1)); s = session()
    if r is None or not r.ok: raise RuntimeError("NSE stock list unavailable")
    d = pd.read_csv(io.StringIO(r.text)); d.columns = [c.strip() for c in d.columns]
    d = d[d["SERIES"].str.strip().isin(["EQ", "BE"])]
    return dict(zip(d["SYMBOL"].str.strip(), d["NAME OF COMPANY"].str.strip()))


def surveillance(s):
    """Symbols on NSE's ASM/GSM lists, or None if NSE refuses the request (it often blocks cloud servers)."""
    get(s, "https://www.nseindia.com/", tries=1)
    out, worked = set(), 0

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k.lower() == "symbol" and isinstance(v, str): out.add(v.strip())
                else: walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
    for u in ("reportASM", "reportGSM"):
        r = get(s, f"https://www.nseindia.com/api/{u}", tries=1, headers={"Referer": "https://www.nseindia.com/", "Accept": "application/json"})
        try: walk(r.json()); worked += 1
        except Exception: print(f"  {u}: not available")
    return out if worked == 2 and out else None


# ------------------------------------------------------------------ prices
def prices(symbols, chunk=100):
    """Two years of daily split- and dividend-adjusted closes and volumes: (close, volume) frames."""
    import yfinance as yf
    start = (datetime.now() - timedelta(days=760)).strftime("%Y-%m-%d")
    C, V, todo = {}, {}, sorted(symbols)
    for attempt in range(2):
        for i in range(0, len(todo), chunk):
            t = [f"{x}.NS" for x in todo[i:i + chunk]]
            try: d = yf.download(t, start=start, auto_adjust=True, group_by="ticker", progress=False, threads=True)
            except Exception as e: print("  Yahoo:", e); continue
            for x in t:
                if x not in d.columns.get_level_values(0): continue
                q = d[x].dropna(subset=["Close"])
                if len(q): C[x[:-3]], V[x[:-3]] = q["Close"], q["Volume"]
        todo = [x for x in todo if x not in C]
        print(f"Prices: {len(C)} stocks, {len(todo)} missing")
        if not todo: break
    tidy = lambda D: pd.DataFrame(D).pipe(lambda f: f.set_axis(pd.to_datetime(f.index).tz_localize(None).normalize())).sort_index()
    C, V = tidy(C), tidy(V)
    real = C.notna().mean(axis=1) > .3            # drop holidays and half-loaded days
    return C[real], V[real]


def nse_day(s, d):
    """NSE's official daily file: {symbol: (close, volume)}, or None if there was no session."""
    r = get(s, f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip", tries=2)
    if r is None or not r.ok or not r.content.startswith(b"PK"): return None
    z = zipfile.ZipFile(io.BytesIO(r.content)); t = pd.read_csv(z.open(z.namelist()[0]))
    t = t[t["SctySrs"].isin(["EQ", "BE"])]
    return {a: (b, v) for a, b, v in zip(t["TckrSymb"], t["ClsPric"], t["TtlTradgVol"])}


def multiple(subject):
    """Shares after / shares before for a bonus, split or consolidation described in NSE's words. 1 = no change."""
    t, n = subject.lower(), r"(\d+(?:\.\d+)?)"; m = 1.0
    if (b := re.search(rf"bonus[^0-9]{{0,25}}{n}\s*:\s*{n}", t)) and not re.search("debenture|ncd|preference", t): m *= (float(b[1]) + float(b[2])) / float(b[2])
    if (x := re.search(rf"(?:split|splt|spl\b|sub-?\s*division|consolidation).*?r[se]\.?\s*{n}.*?\bto\b.*?r[se]\.?\s*{n}", t)) and float(x[2]) > 0: m *= float(x[1]) / float(x[2])
    return m


def explained(ratio, m):
    """True when a one-day price ratio fits an m-for-1 action better than it fits no action."""
    return m != 1 and ratio > 0 and abs(math.log(ratio * m)) < abs(math.log(ratio))


def actions(n, start, end):
    """NSE corporate actions between two dates: [(symbol, ex-date, subject, name)]. n is an nse_session()."""
    r = get(n, f"https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date={start:%d-%m-%Y}&to_date={end:%d-%m-%Y}", headers=NSE)
    return [(x["symbol"].strip(), pd.to_datetime(x["exDate"], format="%d-%b-%Y"), x["subject"], x.get("comp") or "") for x in r.json() if x.get("exDate") not in (None, "-")]


NSE = {"Referer": "https://www.nseindia.com/", "Accept": "application/json"}


def nse_session():
    n = session(); get(n, "https://www.nseindia.com/", tries=1); return n


def top_up(C, V, days, acts=()):
    """Add sessions Yahoo has not loaded yet, rescaling the history when a split or bonus took effect that day."""
    mult = {}
    for x, d, subject, _ in acts: mult[(x, d)] = mult.get((x, d), 1) * multiple(subject)
    split = {x for (x, _), k in mult.items() if k != 1}
    C, V = C.copy(), V.copy()
    for d in sorted(days):
        q = days[d]
        if not q: continue
        if d not in C.index: C.loc[d], V.loc[d] = np.nan, np.nan; C, V = C.sort_index(), V.sort_index()
        n, newest = 0, d == C.index[-1]
        for x in C.columns[C.loc[d].isna()]:
            if x not in q or (not newest and x in split): continue                       # an older gap around a split is left alone
            (close, v), c, k = q[x], C[x].dropna(), mult.get((x, d), 1)
            if newest and len(c) and explained(close / c.iloc[-1], k): C[x] /= k; V[x] *= k
            C.at[d, x], V.at[d, x] = close, v; n += 1
        if n: print(f"Added {n} missing prices for {d.date()} from NSE")
    return C, V


def latest_sessions(s, C, V):
    """Fill anything Yahoo is missing in the last seven weekdays, whole days or single stocks."""
    todo = list(pd.bdate_range(end=datetime.now(IST).date(), periods=7))
    try: acts = actions(nse_session(), todo[0], todo[-1])
    except Exception as e: print("  corporate actions not available:", e); acts = []
    return top_up(C, V, {d: nse_day(s, d) for d in todo}, acts)


# ------------------------------------------------------------------ Screener.in
def num(t):
    t = re.sub(r"[,%₹\xa0]|Cr\.", "", t or "").strip()
    try: return float(t)
    except ValueError: return None


def table(soup, id_):
    n = soup.find(id=id_); t = n.find("table") if n else None
    if t is None or t.find("thead") is None: return [], {}
    head = [h.get_text(strip=True) for h in t.find("thead").find_all("th")][1:]
    rows = {}
    for tr in t.find("tbody").find_all("tr"):
        td = tr.find_all("td")
        if len(td) > 1:
            k = re.sub(r"\s*\+\s*$", "", td[0].get_text(" ", strip=True).replace("\xa0", " ")).strip().lower()
            rows[k] = [num(c.get_text(strip=True)) for c in td[1:]]
    return head, rows


def pick(rows, *names):
    for n in names:
        if n in rows: return rows[n]
    for n in names:
        for k, v in rows.items():
            if k.startswith(n): return v
    return []


def parse(html, sym):
    """One company page -> plain dict, or None when it holds no yearly accounts."""
    soup = BeautifulSoup(html, "lxml")
    h, pl = table(soup, "profit-loss")
    if not h or not any(v is not None for r in pl.values() for v in r): return None
    top = {}
    for li in soup.select("#top-ratios li"):
        n, v = li.select_one(".name"), [num(x.get_text(strip=True)) for x in li.select(".number")]
        if n and v: top[n.get_text(strip=True)] = v[0]
    yr = [i for i, x in enumerate(h) if x != "TTM"]
    P = {"sales": pick(pl, "sales", "revenue"), "opm": pick(pl, "opm %", "financing margin %"), "other_income": pick(pl, "other income"),
         "pbt": pick(pl, "profit before tax"), "net_profit": pick(pl, "net profit"), "eps": pick(pl, "eps in rs")}
    qh, q = table(soup, "quarters"); bh, b = table(soup, "balance-sheet"); ch, c = table(soup, "cash-flow")
    rh, r = table(soup, "ratios"); _, sh = table(soup, "quarterly-shp")
    pledge = next((float(m[1]) for li in soup.select("#analysis li, .pros li, .cons li")
                   if (m := re.search(r"pledged\s+([\d.]+)\s*%", li.get_text(" ", strip=True), re.I))), None)
    h1 = soup.find("h1")
    return {"symbol": sym, "name": h1.get_text(strip=True) if h1 else sym, "fetched": datetime.now(IST).isoformat(timespec="seconds"),
            "industry": [a.get_text(strip=True) for a in soup.select("#peers a[href*='/market/']")],
            "lender_layout": bool(pick(pl, "financing profit")), "price": top.get("Current Price"), "mcap": top.get("Market Cap"),
            "pe": top.get("Stock P/E"), "face": top.get("Face Value"), "roce": top.get("ROCE"), "roe": top.get("ROE"), "pledge": pledge,
            "years": [h[i] for i in yr], "pl": {k: [v[i] for i in yr] if v else [] for k, v in P.items()},
            "ttm": {k: v[h.index("TTM")] if v and "TTM" in h else None for k, v in P.items()},
            "q": {"labels": qh, "sales": pick(q, "sales", "revenue"), "net_profit": pick(q, "net profit")},
            "bs": {"labels": bh, "equity": pick(b, "equity capital"), "reserves": pick(b, "reserves"), "debt": pick(b, "borrowings", "borrowing"),
                   "assets": pick(b, "total assets"), "other_assets": pick(b, "other assets"), "other_liab": pick(b, "other liabilities")},
            "cfo": dict(zip(ch, pick(c, "cash from operating activity"))), "roce_hist": dict(zip(rh, pick(r, "roce %"))),
            "promoter": pick(sh, "promoters")}


def fetch_company(s, sym):
    for path in (f"/company/{sym}/consolidated/", f"/company/{sym}/"):
        r = get(s, "https://www.screener.in" + path)
        if r is not None and r.ok and (rec := parse(r.text, sym)): return rec
    return None


def load_cache():
    return json.loads(gzip.open(CACHE, "rt").read()) if CACHE.exists() else {}


def save_cache(c):
    CACHE.parent.mkdir(exist_ok=True)
    with gzip.open(CACHE, "wt") as f: json.dump(c, f)


def live_mcap(rec, close):
    """Cached market value moved by the adjusted price since the page was read, so splits do no harm."""
    if not rec or not rec.get("mcap") or close is None: return None
    c = close.dropna(); then = c[c.index <= pd.Timestamp(rec["fetched"][:10])]
    return rec["mcap"] * c.iloc[-1] / then.iloc[-1] if len(then) else rec["mcap"]


def refresh(s, cache, symbols, C, rules, minutes):
    u, d, now, end = rules["universe"], rules["data"], datetime.now(IST), time.time() + minutes * 60
    need = []
    for x in symbols:
        rec = cache.get(x)
        if not rec: need.append((0, "", x)); continue
        m = live_mcap(rec, C[x]); near = m and rules["titans"]["min_mcap_cr"] * .8 <= m <= u["max_mcap_cr"] * 1.2
        age = (now - datetime.fromisoformat(rec["fetched"])).total_seconds() / 86400
        if age > d["fresh_days_in_range" if near else "fresh_days_other"]: need.append((1 if near else 2, rec["fetched"], x))
    print(f"Company pages: {len(symbols)} wanted, {len(need)} to fetch")
    good = bad = 0
    for n, (_, _, x) in enumerate(sorted(need), 1):
        if time.time() > end: print("  time budget used up"); break
        rec = fetch_company(s, x)
        if rec: cache[x] = rec; good += 1
        else: bad += 1
        if n % 100 == 0: print(f"  {n}/{len(need)} done, {bad} failed", flush=True); save_cache(cache)
        time.sleep(d["seconds_between_pages"])
    save_cache(cache); print(f"  fetched {good}, failed {bad}")
