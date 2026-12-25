import json, subprocess, sys
import numpy as np, pandas as pd, pytest, yaml
from hunter import data, hunts, track, run

R = yaml.safe_load((data.ROOT / "rules.yaml").read_text())
DAYS = pd.bdate_range(end="2026-12-24", periods=500)


def page(name, g=1.12, debt=20, lender=False):
    Y = [f"Mar {y}" for y in range(2016, 2027)]; n = len(Y)
    sales = [200 * g ** i for i in range(n)]; prof = [s * (.08 + .002 * i) for i, s in enumerate(sales)]
    Q = [f"{m} {y}" for y in (2024, 2025, 2026) for m in ("Mar", "Jun", "Sep", "Dec")][:-1]
    def t(id_, H, rows): return f'<section id="{id_}"><table><thead><tr><th></th>' + "".join(f"<th>{h}</th>" for h in H) + "</tr></thead><tbody>" + "".join(
        f"<tr><td>{k}&nbsp;<span>+</span></td>" + "".join(f"<td>{v:,.2f}{'%' if '%' in k else ''}</td>" for v in vs) + "</tr>" for k, vs in rows.items()) + "</tbody></table></section>"
    qs = [50 * g ** (i / 4) for i in range(len(Q))]
    ind = "Banks" if lender else name[:1] + " goods"
    return (f"<h1>{name}</h1><ul id='top-ratios'>" + "".join(f"<li><span class='name'>{k}</span><span class='number'>{v}</span></li>" for k, v in
            {"Market Cap": "1,200", "Current Price": 100, "Stock P/E": 18, "ROCE": 21, "ROE": 16}.items()) + f"</ul><div id='peers'><a href='/market/x/'>{ind}</a></div>"
            + t("quarters", Q, {"Sales": qs, "Net Profit": [q * .1 for q in qs]})
            + t("profit-loss", Y + ["TTM"], {"Sales": sales + [sales[-1] * 1.05], "OPM %": [12 + .2 * i for i in range(n + 1)], "Other Income": [1] * (n + 1),
                "Profit before tax": [p * 1.3 for p in prof + [prof[-1]]], "Net Profit": prof + [prof[-1]], "EPS in Rs": [p / 10 for p in prof + [prof[-1]]]})
            + t("balance-sheet", Y, {"Equity Capital": [10] * n, "Reserves": [100 * 1.1 ** i for i in range(n)], "Borrowings": [debt] * n, "Other Liabilities": [30] * n,
                "Total Assets": [200 * 1.08 ** i for i in range(n)], "Other Assets": [80 + 3 * i for i in range(n)]})
            + t("cash-flow", Y, {"Cash from Operating Activity": [p * 1.1 for p in prof]}) + t("ratios", Y, {"ROCE %": [15 + .5 * i for i in range(n)]})
            + t("quarterly-shp", Q, {"Promoters": [55] * len(Q)}))


def world(n=60):
    rng, cache, C, V = np.random.default_rng(1), {}, {}, {}
    for i in range(n):
        s = f"S{i:02d}"; rec = data.parse(page(chr(65 + i % 20) + s, 1.05 + .004 * i, lender=i == 5), s); rec["fetched"] = "2026-12-20T00:00:00+05:30"; cache[s] = rec
        C[s] = pd.Series(100 * np.exp(np.cumsum(rng.normal(.0004 + .00002 * i, .015, 500))), DAYS); V[s] = pd.Series(1e6, DAYS)
    c = np.linspace(20, 60, 500); c[-120:-3] = 97 + np.sin(np.arange(117)) ; c[-3:] = [101, 102, 103]
    C["S50"] = pd.Series(c, DAYS); V["S50"] = pd.Series(1e6, DAYS); V["S50"].iloc[-3] = 4e6
    return cache, pd.DataFrame(C), pd.DataFrame(V)


def test_parse():
    r = data.parse(page("Acme"), "ACME")
    assert (r["mcap"], r["roce"], len(r["years"]), r["years"][-1], r["promoter"][-1]) == (1200, 21, 11, "Mar 2026", 55)
    assert r["ttm"]["sales"] > r["pl"]["sales"][-1] and "TTM" not in r["years"] and not r["lender_layout"]
    assert data.parse("<html></html>", "X") is None


def test_year_on_year_uses_same_quarter():
    q = hunts.yoy(data.parse(page("Acme", 1.2), "A"), "sales")
    assert q[0][0] == "Sep 2026" and q[0][1] / q[0][2] == pytest.approx(1.2, abs=.002)


def test_size_survives_a_split():
    rec = {"mcap": 1000, "fetched": "2026-12-01T00:00:00+05:30"}
    assert data.live_mcap(rec, pd.Series(np.where(DAYS > "2026-12-01", 55., 50.), DAYS)) == pytest.approx(1100)


def test_hunts():
    cache, C, V = world(); rows, _ = hunts.build_rows(cache, C, V, {s: 1200 for s in cache}, R, {"S07"})
    assert len(rows) == 59 and "S07" not in {x["symbol"] for x in rows}
    d, p, why = hunts.steady(rows, R); assert 0 < len(p) <= 25 and why["S05"] == "bank or lender" and d.score.between(0, 100).all() and d.score.is_monotonic_decreasing
    ind = [x["industry"] for x in rows if x["symbol"] in p]; assert max(map(ind.count, ind)) <= 5
    g, gp, gw = hunts.growth(rows, R); assert gp and gw["S00"] == "sales growing too slowly"
    b, _, _ = hunts.breakout(rows, R); assert "S50" in b
    x = next(x for x in rows if x["symbol"] == "S50"); assert x["broke_on"] == DAYS[-3] and x["volume_x"] == 4 and x["stop"] < x["price"] and x["risk"] <= 10.01


def test_breakout_needs_volume():
    _, C, V = world(); assert hunts.price_facts(C["S50"], V["S50"] * 0 + 1e6, R["breakout"])["state"] is None


def test_track_enters_next_day_and_stops():
    i = pd.bdate_range("2026-01-01", periods=30); C = pd.DataFrame({"A": np.r_[[100.] * 2, 110, 121, 90, [150.] * 25], "B": 100.}, i)
    l = {"lists": [], "breakouts": []}; day = str(i[1].date())
    for _ in range(2): track.add(l, day, {"steady": ["A"]}, {"A", "B"}, [{"symbol": "A", "session": day, "price": 100., "level": 99., "stop": 95.}])
    assert len(l["lists"]) == len(l["breakouts"]) == 1
    track.measure(l, C, R); b = l["breakouts"][0]
    assert l["lists"][0]["result"]["steady"] == pytest.approx((150 / 110 - 1) * 100)        # bought at 110, not at 100
    assert b["how"] == "stop" and b["closed"] and b["result"] == pytest.approx((90 / 110 - 1) * 100)


def test_whole_run(monkeypatch, tmp_path):
    cache, C, V = world(); monkeypatch.setattr(run, "SITE", tmp_path / "data"); monkeypatch.setattr(track, "FILE", tmp_path / "l" / "ledger.json")
    monkeypatch.setattr(data, "universe", lambda s: {k: k for k in cache}); monkeypatch.setattr(data, "prices", lambda s: (C, V)); monkeypatch.setattr(data, "load_cache", lambda: cache)
    monkeypatch.setattr(data, "latest_sessions", lambda s, C, V: (C, V))
    monkeypatch.setattr(data, "refresh", lambda *a: None); monkeypatch.setattr(data, "surveillance", lambda s: None); monkeypatch.setattr(sys, "argv", ["run"])
    assert run.main() == 1 and not (tmp_path / "data").exists()                             # too few stocks: publish nothing
    real = yaml.safe_load; monkeypatch.setattr(run.yaml, "safe_load", lambda t: (lambda r: (r["data"].update(min_scored=10), r)[1])(real(t)))
    assert run.main() == 0
    j = json.loads((tmp_path / "data/latest.json").read_text()); assert j["lists"]["steady"] and len(j["stocks"]) == 60 and j["surveillance"] is False
    assert len(list((tmp_path / "data/s").glob("*.json"))) == 60


def test_multiple():
    m = data.multiple
    assert m("Bonus 1:1") == 2 and m("Bonus 1:2") == 1.5 and m("Dividend - Rs 5 Per Share") == 1 and m("Bonus Debentures 1:1") == 1
    assert m("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share") == 5 and m("Fv Split Rs.10/- To Re.1/-") == 10 and m(" Fv Splt Frm Rs 10 To Rs 2") == 5
    assert m("Consolidation Of Shares From Re 1/- To Rs 10/-") == pytest.approx(.1) and m("Annual General Meeting/Dividend - Rs 2 Per Share/Bonus 3:1") == 4


def test_top_up_handles_a_split():
    i = pd.to_datetime(["2026-12-22", "2026-12-23"]); d = pd.Timestamp("2026-12-24"); P = lambda: (pd.DataFrame({"A": [100., 100], "B": [50., 50]}, i), pd.DataFrame({"A": [10., 10], "B": [5., 5]}, i))
    C, V = data.top_up(*P(), {d: {"A": (51, 30), "B": (51, 6)}, i[1]: None}, [("A", d, "Bonus 1:1", ""), ("B", d, "Bonus 1:1", "")])
    assert list(C["A"]) == [50, 50, 51] and list(V["A"]) == [20, 20, 30]
    assert list(C["B"]) == [50, 50, 51]                                                    # Yahoo had already adjusted this one


def test_top_up_fills_single_missing_stocks():
    i = pd.to_datetime(["2026-12-22", "2026-12-23", "2026-12-24"]); C = pd.DataFrame({"A": [1., 2, 3], "B": [1., np.nan, np.nan]}, i)
    c, v = data.top_up(C, C * 0, {i[1]: {"A": (9, 9), "B": (2, 5)}, i[2]: {"A": (9, 9), "B": (3, 6)}})
    assert list(c["A"]) == [1, 2, 3] and list(c["B"]) == [1, 2, 3] and v["B"].iloc[-1] == 6


def test_titans():
    cache, C, V = world(); rows, _ = hunts.build_rows(cache, C, V, {s: 300 + 20 * i for i, s in enumerate(cache)}, R | {"universe": {"min_mcap_cr": 200, "max_mcap_cr": 2300}}, set())
    ok, p, why = hunts.titans(rows, R); f = {x["symbol"]: x for x in rows}
    assert len(p) == min(25, len(ok)) and all(f[s]["ps"] < 1 for s in ok) and p == sorted(p, key=lambda s: -f[s]["ret12"]) and "price-to-sales of 1 or more" in why.values()


def test_new_hunt_joins_the_record_without_touching_the_old_list():
    l = {"lists": [], "breakouts": []}; track.add(l, "2026-12-25", {"steady": ["A"]}, {"A"}, []); track.add(l, "2026-12-26", {"steady": ["B"], "titans": ["C"]}, {"C"}, [])
    assert [x["picks"] for x in l["lists"]] == [{"steady": ["A"]}, {"titans": ["C"]}]
