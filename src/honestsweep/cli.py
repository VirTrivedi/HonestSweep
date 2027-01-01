from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
from pathlib import Path

from . import __version__
from .diagnostics import data_windows, render_cli
from .errors import HonestSweepError, LedgerError, exit_code_for
from .ppy import resolve_ppy
from .results import Results, autocorr_diagnostic, data_window_stats
from .store import DB_NAME, home, is_reset_folder
from .study import Study


def _finite(o):
    """Make a value strict-JSON safe: NaN/inf become null (recursively)."""
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


def _dumps(obj, **kw) -> str:
    return json.dumps(_finite(obj), ensure_ascii=False, default=str, allow_nan=False, **kw)


def _ledger_rows(study) -> tuple[list[str], list[tuple]]:
    """Every ledger row (failed trials included), straight from the ledger, in trial_id order."""
    return study.ledger.export_rows()


def _render_export(cols: list[str], rows: list[tuple], fmt: str) -> str:
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(cols)
        w.writerows(rows)  # params stays the ledger's JSON text
        return buf.getvalue()
    out = []
    for r in rows:
        d = dict(zip(cols, r))
        try:
            d["params"] = json.loads(d["params"])
        except (TypeError, ValueError):
            pass  # keep whatever text the ledger holds
        out.append(d)
    return _dumps(out, indent=2) + "\n"


def _write_bytes_stdout(data: bytes) -> None:
    # always UTF-8, whatever the console/pipe encoding is (non-ASCII params must round-trip)
    buf = getattr(sys.stdout, "buffer", None)
    if buf is not None:
        buf.write(data); buf.flush()
    else:
        sys.stdout.write(data.decode("utf-8"))


def _ledger_ppy(s):
    return resolve_ppy(s.ledger, s.data)


def main(argv=None) -> int:
    try:
        return _main(argv)
    except BrokenPipeError:
        # reader went away (`... | head`): not an error. Point stdout at devnull so the
        # interpreter's final flush cannot raise again (see the Python docs on SIGPIPE).
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (OSError, ValueError, AttributeError):
            pass
        return 0


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="honestsweep")
    ap.add_argument("--version", action="version", version=f"honestsweep {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("ls", help="list studies under the honestsweep home")
    ls.add_argument("--all", action="store_true",
                    help="also list the folders Study.reset moved aside (<study>.reset-<timestamp>)")
    sh = sub.add_parser("show", help="summarize a study's ledger (or --json for the honest() statistics)"); sh.add_argument("study")
    sh.add_argument("--json", action="store_true", help="print the honest() statistics as JSON")
    ex = sub.add_parser("export", help="dump every ledger row (failed trials included) as CSV or JSON")
    ex.add_argument("study")
    ex.add_argument("--format", choices=["csv", "json"], default="csv")
    ex.add_argument("--out", default=None, help="write to this file (parent dirs are created); default stdout")
    rp = sub.add_parser("report", help="write the self-contained HTML report for a study"); rp.add_argument("study"); rp.add_argument("-o", "--output", default="report.html")
    a = ap.parse_args(argv)
    if a.cmd == "ls":
        root = home()
        found = sorted(root.glob(f"*/{DB_NAME}")) if root.exists() else []
        if not a.all:  # the folders Study.reset moved aside are history, not studies
            found = [p for p in found if not is_reset_folder(p.parent.name)]
        rc = 0
        for p in found:
            try:
                with Study.open(p.parent.name) as st:
                    rows, distinct = st.ledger.count_rows(), st.ledger.count_trials()
            except LedgerError as e:
                print(f"honestsweep: {e}", file=sys.stderr); rc = 1
                continue
            print(f"{p.parent.name}\t{distinct} distinct trials, {rows} ledger rows")
        if not found:
            print(f"honestsweep: no studies under {root}", file=sys.stderr)
        return rc
    try:
        s = Study.open(a.study)  # validates the name too (UsageError)
    except HonestSweepError as e:
        print(f"honestsweep: {e}", file=sys.stderr); return exit_code_for(e)
    try:
        return _command(a, s)
    finally:
        s.close()


def _command(a, s) -> int:
    if a.cmd == "export":
        cols, rows = _ledger_rows(s)
        data = _render_export(cols, rows, a.format).encode("utf-8")
        if a.out is None:
            _write_bytes_stdout(data)
        else:
            out = Path(a.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            print(f"wrote {len(rows)} ledger rows to {out}", file=sys.stderr)
        return 0
    if a.cmd in ("report", "show"):
        try:
            _ledger_ppy(s)
        except HonestSweepError as e:
            print(f"honestsweep: {e}", file=sys.stderr); return exit_code_for(e)
    t = s.trials()
    if a.cmd == "show" and a.json:
        ok = t[t.status == "ok"]
        if ok.empty:
            print("no successful trials", file=sys.stderr); return 1
        h = Results(s, _ledger_ppy(s), data_hash=ok.iloc[-1]["data_hash"]).honest()
        _write_bytes_stdout((_dumps(h.to_dict(), indent=2) + "\n").encode("utf-8"))
        return 0
    if a.cmd == "show":
        print(f"{a.study}: {len(t)} ledger rows, {t[['code_hash','params']].drop_duplicates().shape[0]} distinct trials, "
              f"{(t.status == 'failed').sum()} failed, {t.code_hash.nunique()} code version(s)")
        if (d := s.ledger.env_diagnostic()) is not None:
            print(render_cli(d))
        n_ext = s.ledger.external_total()
        if n_ext:
            print(f"{n_ext} external trial(s) recorded; they count toward N")
        if (d := data_windows(*data_window_stats(t))) is not None:
            print(render_cli(d))
        print(t.tail(10)[["trial_id", "params", "status", "sharpe"]].to_string(index=False))
        ok = t[t.status == "ok"]
        if not ok.empty:
            ac1, vif = Results(s, _ledger_ppy(s), data_hash=ok.iloc[-1]["data_hash"])._autocorrelation()
            if (d := autocorr_diagnostic(ac1, vif)) is not None:
                print(render_cli(d))
        return 0
    # report needs the data hash of the latest ok trial; reopen without data via ledger only
    if t.empty:
        print(f"{a.study}: no trials recorded; nothing to report", file=sys.stderr); return 1
    ok = t[t.status == "ok"]
    latest = (ok if not ok.empty else t).iloc[-1]["data_hash"]
    if ok.empty:
        print("warning: no successful trials; writing a report of the failures only "
              "(no statistics)", file=sys.stderr)
    print(Results(s, _ledger_ppy(s), data_hash=latest).report(a.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
