import io, zipfile, json, sys
import pandas as pd
sys.path.insert(0, ".")
from hunter import data
s = data.session()
def old(d):
    r = data.get(s, f"https://nsearchives.nseindia.com/content/historical/EQUITIES/{d:%Y}/{d:%b}/cm{d:%d}{d:%b}{d:%Y}bhav.csv.zip".replace(f"{d:%b}", f"{d:%b}".upper()), tries=1)
    print(d.date(), r is not None and r.status_code, r is not None and len(r.content), end=" ")
    if r is None or not r.content.startswith(b"PK"): print(); return None
    z = zipfile.ZipFile(io.BytesIO(r.content)); t = pd.read_csv(z.open(z.namelist()[0])); print(list(t.columns), len(t)); return t
for d in ("2010-12-01", "2011-12-01", "2013-06-03", "2015-06-30", "2020-06-30", "2024-07-04"): old(pd.Timestamp(d))
for d in ("2024-07-10",): print("new", d, bool(data.nse_day(s, pd.Timestamp(d))))
# is PREVCLOSE adjusted on ex-split days?  INFY bonus 1:1 15-Jun-2015, HDFCBANK split 19-Sep-2019, EICHERMOT split 24-Aug-2020
for sym, a, b in (("INFY", "2015-06-12", "2015-06-15"), ("HDFCBANK", "2019-09-18", "2019-09-19"), ("EICHERMOT", "2020-08-21", "2020-08-24")):
    for d in (a, b):
        t = old(pd.Timestamp(d))
        if t is not None: print("   ", sym, t[(t.SYMBOL == sym) & (t.SERIES == "EQ")][["OPEN", "CLOSE", "PREVCLOSE"]].values.tolist())
n = data.session(); data.get(n, "https://www.nseindia.com/", tries=1); H = {"Referer": "https://www.nseindia.com/", "Accept": "application/json"}
for u in ("api/corporate-pledgedata?index=equities", "api/corporates-corporateActions?index=equities&from_date=01-06-2015&to_date=30-06-2015", "api/corporate-sast-reg31?index=equities", "api/corporate-pledgedata?index=equities&symbol=WEBELSOLAR"):
    r = data.get(n, "https://www.nseindia.com/" + u, tries=1, headers=H)
    try:
        j = r.json(); L = j if isinstance(j, list) else j.get("data", j); print(u, r.status_code, type(j).__name__, len(L), json.dumps(L[:2] if isinstance(L, list) else L)[:1500])
        if isinstance(L, list): print("   WEBSOL:", json.dumps([x for x in L if "websol" in json.dumps(x).lower()][:3])[:1500])
    except Exception as e: print(u, r is not None and r.status_code, e)
for u in ("https://nsearchives.nseindia.com/content/equities/symbolchange.csv",):
    r = data.get(s, u, tries=1); print(u, r.status_code, r.text[:300].replace("\n", " | "), r.text.count("\n"))
for x in ("ACME", "TCS", "GEOMETRIC", "BHUSANSTL", "ABAN", "KFA", "NIITTECH", "GUJNRECOKE"):
    rec = data.fetch_company(s, x); print(x, rec and (rec["name"], rec["years"][:1], rec["years"][-1:], rec["mcap"], rec["price"], len(rec["years"])))
import yfinance as yf
for t in ("^NSEI", "^CNXSC", "NIFTYSMLCAP250.NS", "^CRSLDX", "NIFTY_MICROCAP250.NS"):
    d = yf.download(t, start="2010-12-01", progress=False, auto_adjust=False)
    print(t, len(d), d.index.min(), d.index.max())
