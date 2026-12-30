"""Security regression tests (see docs/security-audit.md)."""
import re
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.ledger import Ledger

XSS = "</script><img src=x onerror=alert(1)>"


class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: list[tuple[str, dict]] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def _data():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"ret": rng.normal(0.0005, 0.01, 300)},
                        index=pd.bdate_range("2020-01-01", periods=300))


def _hostile_report(tmp_path, param_names=("a", "b")):
    pa, pb = param_names

    def strat(data, **kw):
        if kw[pb] == "bad" + XSS:
            raise ValueError("boom " + XSS)
        return data["ret"].rolling(5).mean().dropna() + 0.0001 * (len(str(kw[pa])) % 3)

    s = hs.Study("s" + XSS + "\"'&\u2028", data=_data(), root=tmp_path / "st")
    s.strategy(strat)
    res = s.run({pa: ["x" + XSS, "y\"'\u2028", "z"], pb: ["ok" + XSS, "ok2", "bad" + XSS]},
                n_jobs=1, progress=False)
    s.ledger.con.execute("UPDATE trials SET code_hash=?", (XSS,))  # as if from a merged ledger
    s.ledger.con.commit()
    return open(res.report(str(tmp_path / "r.html")), encoding="utf-8").read()


def test_report_hostile_strings_cannot_break_out(tmp_path):
    page = _hostile_report(tmp_path)
    assert "<img src=x" not in page
    assert page.count("<script") == page.count("</script>")
    t = _Tags()
    t.feed(page)
    assert {tag for tag, _ in t.tags} <= {
        "html", "head", "meta", "title", "style", "body", "h1", "h2", "p", "div", "table", "thead",
        "tbody", "tr", "th", "td", "b", "script"}
    assert not any(k.startswith("on") for _, a in t.tags for k in a)
    scripts = re.findall(r"<script.*?</script>", page, re.DOTALL)
    assert not any("\u2028" in s or "\u2029" in s for s in scripts)


@pytest.mark.xfail(strict=True, reason="report/ does not escape param names/values used as plotly "
                   "axis titles and tick labels; plotly.js renders <a href> in them (docs/security-audit.md, F1)")
def test_report_plotly_labels_do_not_carry_markup(tmp_path):
    link = '<a href="https://example.invalid/">click</a>'
    page = _hostile_report(tmp_path, param_names=("a" + link, "b" + link))
    # plotly.js interprets a small HTML subset in titles/labels; markup must arrive escaped
    assert "\\u003ca href" not in page


def test_ledger_rejects_traversal_cache_key(tmp_path):
    pd.Series([1.0, 2.0], name="returns").to_frame().to_parquet(tmp_path / "secret.parquet")
    led = Ledger(tmp_path / "st")
    led.add({"study": "x", "params": "{}", "code_hash": "c", "data_hash": "d",
             "cache_key": "../../secret", "status": "ok", "n_obs": 2, "sharpe": 1.0})
    assert led.has_ok("../../secret") is False
    with pytest.raises(ValueError, match="invalid cache_key"):
        led.load_returns("../../secret")
    led.close()


def test_ledger_still_accepts_real_cache_keys(tmp_path):
    from honestsweep.hashing import cache_key
    k = cache_key("c", "d", {"a": 1})
    led = Ledger(tmp_path / "st")
    led.add({"study": "x", "params": "{}", "code_hash": "c", "data_hash": "d", "cache_key": k,
             "status": "ok", "n_obs": 2, "sharpe": 1.0}, pd.Series([0.1, 0.2]))
    assert led.has_ok(k)
    assert led.load_returns(k).tolist() == [0.1, 0.2]
    led.close()


@pytest.mark.parametrize("name", ["..", ".", "", "../x", "a/b", "a\\b", "/abs/path", "a\0b"])
def test_open_rejects_traversal_names(tmp_path, monkeypatch, name):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    hs.Study("real", root=tmp_path / "outside" / "real").ledger.close()
    with pytest.raises(ValueError, match="invalid study name"):
        hs.Study.open(name)
    with pytest.raises(ValueError, match="invalid study name"):
        hs.Study(name)


def test_open_with_explicit_root_still_works(tmp_path):
    hs.Study("real", root=tmp_path / "x").ledger.close()
    assert hs.Study.open("real", root=tmp_path / "x").name == "real"
