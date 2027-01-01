"""Security regression tests (see docs/security-audit.md)."""
import html
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.ledger import Ledger
from tests.helpers import store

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
    store.live_exec(s, "UPDATE trials SET code_hash=?", (XSS,))  # as if from a merged ledger
    return open(res.report(str(tmp_path / "r.html")), encoding="utf-8").read()


def test_report_hostile_strings_cannot_break_out(tmp_path):
    page = _hostile_report(tmp_path)
    assert "<img src=x" not in page
    assert page.count("<script") == page.count("</script>")
    t = _Tags()
    t.feed(page)
    assert {tag for tag, _ in t.tags} <= {
        "html", "head", "meta", "title", "style", "body", "h1", "h2", "p", "div", "table", "thead",
        "tbody", "tr", "th", "td", "b", "script", "span", "button"}
    assert not any(k.startswith("on") for _, a in t.tags for k in a)
    scripts = re.findall(r"<script.*?</script>", page, re.DOTALL)
    assert not any("\u2028" in s or "\u2029" in s for s in scripts)


def test_report_plotly_labels_do_not_carry_markup(tmp_path):
    link = '<a href="https://example.invalid/">click</a>'
    page = _hostile_report(tmp_path, param_names=("a" + link, "b" + link))
    # plotly.js interprets a small HTML subset in titles/labels; markup must arrive escaped
    # the paginated table keeps its rows as inert JSON blocks (<, >, & are \\u-escaped there);
    # what plotly sees must not contain markup
    plots = re.sub(r'<script type="application/json" data-page.*?</script>', "", page, flags=re.DOTALL)
    assert "\\u003ca href" not in plots
    assert "\\u0026lt;a href" in plots or "&lt;a href" in plots  # present, but escaped


def _heatmap_json(page):
    """The Plotly.newPlot(...) payload of the parameter heatmap, as python objects."""
    import json
    for m in re.finditer(r"Plotly\.newPlot\(\s*\"[^\"]+\",\s*(\[.*?\]),\s*(\{.*?\})\s*,\s*\{", page, re.DOTALL):
        try:
            data = json.loads(m.group(1))
            layout = json.loads(m.group(2))
        except ValueError:
            continue
        if data and data[0].get("type") == "heatmap" and "colorscale" in data[0] and len(data[0].get("x", [])) != 0 \
                and "xaxis" in layout and "title" in layout["xaxis"]:
            return data[0], layout
    raise AssertionError("parameter heatmap not found")


HOSTILE = ["<b>x</b> & \"q\" 'z' " + XSS, "a&b", "<br>"]


def test_report_hostile_param_names_values_and_study_name_escaped(tmp_path):
    def strat(data, **kw):
        return data["ret"].rolling(5).mean().dropna() + 0.0001 * (len(str(kw)) % 7)

    n1, n2 = "n1<b>&" + XSS, "n2\"'&<br>"
    s = hs.Study("st" + XSS + "&\"'", data=_data(), root=tmp_path / "st")
    s.strategy(strat)
    res = s.run({n1: HOSTILE, n2: [XSS, "p&q", "r"]}, n_jobs=1, progress=False)
    page = Path(res.report(str(tmp_path / "r.html"))).read_text(encoding="utf-8")
    assert "<img src=x" not in page and "onerror=alert(1)>" not in page.replace("&gt;", "")
    t = _Tags()
    t.feed(page)
    assert not any(k.startswith("on") for _, a in t.tags for k in a)
    assert not any(tag in ("img", "a", "br") for tag, _ in t.tags)
    data, layout = _heatmap_json(page)
    texts = [layout["xaxis"]["title"]["text"], layout["yaxis"]["title"]["text"], *data["x"], *data["y"]]
    for text in texts:
        assert "<" not in text and ">" not in text  # no markup reaches plotly.js
    assert {n1, n2} == {html.unescape(layout["xaxis"]["title"]["text"]),
                        html.unescape(layout["yaxis"]["title"]["text"])}
    assert set(map(html.unescape, data["y"] + data["x"])) >= {"a&b", "<br>", "p&q", "r", XSS}


def test_report_plain_heatmap_labels_not_double_escaped(tmp_path):
    def strat(data, **kw):
        return data["ret"].rolling(5).mean().dropna() + 0.0001 * kw["fast"]

    s = hs.Study("plain", data=_data(), root=tmp_path / "st")
    s.strategy(strat)
    res = s.run({"fast": [1, 2, 3], "slow_window": ["a b", "c-d", "e_f"]}, n_jobs=1, progress=False)
    page = Path(res.report(str(tmp_path / "r.html"))).read_text(encoding="utf-8")
    data, layout = _heatmap_json(page)
    assert sorted(data["x"] + data["y"]) == sorted(["a b", "c-d", "e_f", "1", "2", "3"])
    assert {layout["xaxis"]["title"]["text"], layout["yaxis"]["title"]["text"]} == {"fast", "slow_window"}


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
    from honestsweep.identity import cache_key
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
