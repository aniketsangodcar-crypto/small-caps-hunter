import json, sys
sys.path.insert(0, ".")
from hunter import data
n = data.nse_session()
for u in ("corporate-announcements?index=equities&symbol=WEBELSOLAR&from_date=01-12-2026&to_date=24-12-2026", "corporate-announcements?index=equities&from_date=02-12-2026&to_date=03-12-2026",
          "corporate-sast-reg31?index=equities&from_date=01-12-2026&to_date=05-12-2026", "corporates-sast-reg31?index=equities", "corporate-pledge?index=equities&symbol=WEBELSOLAR", "corporate-sast-reg29?index=equities&from_date=01-12-2026&to_date=05-12-2026"):
    r = data.get(n, "https://www.nseindia.com/api/" + u, tries=1, headers=data.NSE)
    try:
        j = r.json(); L = j if isinstance(j, list) else j.get("data", []); hit = [x for x in L if any(w in json.dumps(x).lower() for w in ("pledge", "encumb", "31(1)", "takeover"))]
        print(u, len(L), "hits", len(hit), json.dumps(L[:1])[:700]); print("   ", [(x.get("symbol"), x.get("desc"), (x.get("attchmntText") or "")[:160]) for x in hit[:12]])
    except Exception as e: print(u, r is not None and r.status_code, type(e).__name__)
