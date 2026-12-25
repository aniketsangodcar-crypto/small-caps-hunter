import numpy as np, pandas as pd, pytest
from backtest import run as b


def test_year_labels():
    assert b.year_end("Mar 2015") == (pd.Timestamp("2015-03-31"), 12) and b.year_end("Mar 200618m") == (pd.Timestamp("2006-03-31"), 18)
    assert b.year_end("Jun 2006\n            \n            (S)15m") == (pd.Timestamp("2006-06-30"), 15) and b.year_end("Mar 2013\n     (S)") == (pd.Timestamp("2013-03-31"), 12)


def test_rename_chain_respects_dates():
    f = b.latest_name({"A": [(pd.Timestamp("2015-01-01"), "B", "")], "B": [(pd.Timestamp("2018-01-01"), "C", "")]})
    assert f("A", pd.Timestamp("2014-01-01")) == "C" and f("A", pd.Timestamp("2016-01-01")) == "A" and f("B", pd.Timestamp("2016-01-01")) == "C"


def test_panel_adjusts_and_keeps_real_losses():
    d = pd.bdate_range("2020-01-01", periods=6); px = {"S": [100, 100, 51, 52, 52, 52], "L": [100, 100, 100, 40, 40, 40], "D": [100, 100, 100, 100, 45, 45]}
    got = {x: (list(px), np.array([px[k][i] for k in px], "f4"), np.ones(3, "f4")) for i, x in enumerate(d)}
    C, T, A, n = b.panel(got, [("S", d[2], "Bonus 1:1", ""), ("D", d[4], "Demerger", "")], lambda s, d: s)
    assert A["S"].tolist() == [50, 50, 51, 52, 52, 52] and A["L"].iloc[-1] / A["L"].iloc[0] == pytest.approx(.4) and A["D"].iloc[-1] == pytest.approx(A["D"].iloc[0])


def test_simulation_buys_after_the_list_and_charges_costs():
    ix = pd.bdate_range("2020-01-01", periods=70); p = np.full((70, 2), 100.); p[21:, 0] = 200; p[41:, 0] = 300                 # doubles the day AFTER the first list
    form = [ix[20], ix[40], ix[60]]; f = b.simulate({form[0]: ["A"], form[1]: ["B"]}, form, p, {"A": 0, "B": 1}, ix, p)
    assert f.gross.tolist() == [pytest.approx(.5), 0] and f.net.iloc[0] == pytest.approx(1.5 * .995 - 1) and f.net.iloc[1] == pytest.approx(-.01)


def test_past_shares_undo_bonus_but_keep_dilution():
    d = pd.bdate_range("2015-01-01", periods=5); rec = {"mcap": 200, "price": 10, "years": ["Mar 2015", "Mar 2020"], "pl": {"sales": [100, 200], "eps": [1, 1], "net_profit": [5, 5]}, "bs": {"labels": ["Mar 2015", "Mar 2020"], "equity": [5, 20]}}
    L, _ = b.facts(rec, pd.Series([10.] * 5, d), None, [(pd.Timestamp("2017-01-01"), 2)])
    assert L[0][3] == pytest.approx(10) and L[1][3] == pytest.approx(20) and L[0][0] == pd.Timestamp("2015-06-30")               # half the old gap was the bonus, half was new money


def test_whole_backtest_offline(monkeypatch, tmp_path):
    import yfinance as yf, json
    from tests.test_hunter import page
    from hunter import data
    ix = pd.bdate_range("2013-01-01", "2020-12-31"); rng = np.random.default_rng(0); n = 60; names = [f"S{i:02d}" for i in range(n)]
    px = 100 * np.exp(np.cumsum(rng.normal(.0004, .02, (len(ix), n)), axis=0)); px[1500:, 5] = np.nan
    got = {d: ([s for s, v in zip(names, px[i]) if v == v], px[i][px[i] == px[i]].astype("f4"), np.full(int((px[i] == px[i]).sum()), 5, "f4")) for i, d in enumerate(ix)}
    recs = {}
    for i, s in enumerate(names):
        r = data.parse(page(s, 1.05), s); r["mcap"], r["price"] = 600., float(px[~np.isnan(px[:, i]), i][-1])
        r["years"] = [f"Mar {y}" for y in range(2010, 2021)]; r["bs"]["labels"] = r["years"]; r["pl"]["sales"] = [400. + 20 * i] * 11; recs[s] = r
    monkeypatch.setattr(b, "keep", lambda k, f: {"renames": {}, "actions": [], "raw": got, "nse": {s: s for s in names if s != "S05"}}[k]); monkeypatch.setattr(b.data, "universe", lambda s: {s: s for s in names if s != "S05"})
    monkeypatch.setattr(b, "pages", lambda *a: recs); monkeypatch.setattr(b, "OUT", tmp_path / "b.json")
    def dl(t, **k):
        if isinstance(t, str): return pd.DataFrame({"Close": np.linspace(100, 200, len(ix))}, ix)
        return pd.concat({"Close": pd.DataFrame({x: px[:, names.index(x[:-3])] for x in t}, ix)}, axis=1)
    monkeypatch.setattr(yf, "download", dl)
    b.main(); j = json.loads((tmp_path / "b.json").read_text())
    assert j["coverage"]["yahoo_agree"] > 95 and j["coverage"]["left_nse"] == 1 and len(j["curve"]["d"]) == len(j["curve"]["titans"]) == len(j["curve"]["n500"])
    assert j["runs"]["titans"]["net"]["cagr"] < j["runs"]["titans"]["gross"]["cagr"] and set(j["runs"]["titans"]["yearly"]) == {str(y) for y in range(2015, 2021)}
