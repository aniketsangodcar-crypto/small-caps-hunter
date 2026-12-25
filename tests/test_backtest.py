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
