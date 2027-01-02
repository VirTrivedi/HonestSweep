from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
from pathlib import Path
from typing import Literal

from ._version import __version__
from .analysis import autocorr_diagnostic, data_window_stats
from .diagnostics import data_windows, render_cli
from .errors import HonestSweepError, LedgerError, UsageError, exit_code_for
from .ppy import resolve_ppy
from .results import Results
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


def _limit_arrow_threads() -> None:
    """Run Arrow's CPU thread pool with one thread for this CLI process.

    The CLI reads small parquet ledgers, so extra threads buy nothing. At the oldest supported
    dependency pins the pool's exit-time teardown intermittently aborts the process (SIGABRT,
    "terminate called without an active exception"); one thread avoids it. It is a tuning call
    and must never break the CLI, so any failure is ignored. Only the CLI process is touched,
    never library calls. See docs/troubleshooting.md ("honestsweep exits with SIGABRT").
    """
    try:
        import pyarrow as pa

        pa.set_cpu_count(1)
    except Exception:  # noqa: BLE001, S110 - best-effort tuning call
        pass


def main(argv=None) -> int:
    _limit_arrow_threads()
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
    vf = sub.add_parser("verify", help="check every ledger row against its returns file (exit 1 if any is damaged)")
    vf.add_argument("study")
    vf.add_argument("--json", action="store_true", help="print the integrity report as JSON")
    pr = sub.add_parser("prune", help="move orphan and superseded returns files aside (dry run unless --apply)")
    pr.add_argument("study")
    pr.add_argument("--orphans", action="store_true", help="consider returns files no ledger row refers to")
    pr.add_argument("--superseded", action="store_true", help="consider returns files of older runs a forced rerun replaced")
    pr.add_argument("--min-age", default="1h", metavar="AGE",
                    help="skip files younger than this (default 1h; a number of seconds, or with s/m/h/d)")
    pr.add_argument("--i-know-writers-are-stopped", action="store_true", dest="writers_stopped",
                    help="allow --min-age below 60 seconds (only when no sweep is writing to the study)")
    pr.add_argument("--apply", action="store_true",
                    help="move the files to returns-pruned/<timestamp>/ (needs --orphans and/or --superseded)")
    pr.add_argument("--delete", action="store_true", help="with --apply: delete the files for good instead of moving them")
    pr.add_argument("--json", action="store_true", help="print the plan or result as JSON")
    rb = sub.add_parser("robustness", help="how fast the best configuration's Sharpe falls away when its parameters "
                        "move (a diagnostic, not part of show --json)")
    rb.add_argument("study")
    rb.add_argument("--json", action="store_true", help="print the robustness result as JSON")
    rb.add_argument("--neighbourhood", choices=["axial", "full"], default="axial",
                    help="axial: one parameter at a time (default); full: any subset of up to 3 parameters")
    rb.add_argument("--include-adaptive", action="store_true", dest="include_adaptive",
                    help="keep Optuna and proposed trials in the neighbourhood (adds robust.adaptive)")
    rb.add_argument("--scale", action="append", default=[], metavar="NAME=linear|log",
                    help="spacing of one parameter's axis; repeatable")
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
                print(f"honestsweep: {e}", file=sys.stderr); rc = max(rc, exit_code_for(e))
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
    except HonestSweepError as e:  # a ledger or analysis error: one clean line, not a traceback
        print(f"honestsweep: {e}", file=sys.stderr); return exit_code_for(e)
    finally:
        s.close()


def _verify(a, s) -> int:
    rep = s.ledger.verify()
    if a.json:
        doc = {"ok": rep.ok, "checked": rep.checked,
               "problems": [{"kind": p.kind, "cache_key": p.cache_key, "detail": p.detail} for p in rep.problems],
               "orphans": rep.orphans, "superseded": rep.superseded}
        _write_bytes_stdout((_dumps(doc, indent=2) + "\n").encode("utf-8"))
    else:
        print(rep)
        if not rep.ok:
            print(f"{len(rep.problems)} problem(s) in {rep.checked} returns file(s) checked")
        # informational only: neither changes the exit status
        for label, names in (("orphan", rep.orphans), ("superseded", rep.superseded)):
            if names:
                print(f"{len(names)} {label} returns file(s) (informational): {', '.join(names)}")
    return 0 if rep.ok else 1


def _parse_age(text: str) -> float:
    """``90``, ``30m``, ``1h``, ``2d`` -> seconds (a bare number is seconds)."""
    t = text.strip().lower()
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}.get(t[-1:], None)
    try:
        v = float(t[:-1] if mult else t) * (mult or 1)
    except ValueError:
        v = math.nan
    if not math.isfinite(v) or v < 0:
        raise UsageError(f"--min-age {text!r}: expected a number of seconds or a duration like 30m, 1h, 2d")
    return v


def _size(n: int) -> str:
    return f"{n} byte(s)" if n < 1024 else f"{n / 1024:.1f} KiB" if n < 1 << 20 else f"{n / (1 << 20):.1f} MiB"


def _prune(a, s) -> int:
    if a.delete and not a.apply:
        raise UsageError("--delete needs --apply (a dry run deletes nothing)")
    if a.apply and not (a.orphans or a.superseded):
        raise UsageError("say what to prune: add --orphans and/or --superseded (nothing is applied by default)")
    min_age = _parse_age(a.min_age)
    if min_age < 60 and not a.writers_stopped:
        raise UsageError(f"--min-age {a.min_age} is below 60 seconds: a file a running sweep has just written, "
                         "whose row is not yet in the ledger, would be moved and that row would then point at a "
                         "missing file. If no sweep is writing to this study, add --i-know-writers-are-stopped")
    rep = s.ledger.prune(orphans=a.orphans, superseded=a.superseded, min_age=min_age,
                         apply=a.apply, delete=a.delete)
    if a.json:
        _write_bytes_stdout((_dumps(rep.to_dict(), indent=2) + "\n").encode("utf-8"))
        return 0 if rep.ok else 1
    shown = rep.done if rep.applied else rep.items
    verb = ("deleted" if rep.deleted else "moved") if rep.applied else ("would delete" if rep.deleted else "would move")
    for i in shown:
        print(f"{i.kind}\t{i.name}\t{i.bytes}")
    no = sum(i.kind == "orphan" for i in shown)
    head = f"{'prune' if rep.applied else 'prune (dry run)'}: {verb} {no} orphan and {len(shown) - no} superseded file(s), {_size(rep.bytes)}"
    if rep.destination is not None:
        head += f", to returns-pruned/{rep.destination.name}"
    print(head)
    if rep.skipped_young:
        print(f"skipped {len(rep.skipped_young)} file(s) younger than {a.min_age} (a writer may be mid-trial): "
              + ", ".join(rep.skipped_young))
    for name, err in rep.failed:
        print(f"could not process {name}: {err}", file=sys.stderr)
    if not rep.applied and rep.items:
        print("nothing was changed; add --apply with --orphans and/or --superseded to move these files")
    return 0 if rep.ok else 1


def _parse_scale(items: list[str]) -> dict[str, Literal["linear", "log"]]:
    out: dict[str, Literal["linear", "log"]] = {}
    for it in items:
        name, sep, how = it.rpartition("=")
        if not sep or not name or how not in ("linear", "log"):
            raise UsageError(f"--scale {it!r}: expected NAME=linear or NAME=log")
        if name in out:
            raise UsageError(f"--scale {name!r} given more than once")
        out[name] = "log" if how == "log" else "linear"
    return out


def _robustness(a, s) -> int:
    scale = _parse_scale(a.scale)
    _ledger_ppy(s)
    t = s.trials()
    ok = t[t.status == "ok"]
    if ok.empty:
        print("no successful trials", file=sys.stderr); return 1
    res = Results(s, _ledger_ppy(s), data_hash=ok.iloc[-1]["data_hash"])
    r = res.robustness(neighbourhood=a.neighbourhood, include_adaptive=a.include_adaptive, scale=scale or None)
    cat = sorted(ax.name for ax in r.axes if ax.kind == "categorical" and ax.name in scale)
    if cat:
        raise UsageError(f"--scale applies to ordered (numeric) parameters; {cat} is categorical")
    if a.json:
        _write_bytes_stdout((_dumps(r.to_dict(), indent=2) + "\n").encode("utf-8"))
        return 0
    print(f"{a.study}: parameter robustness ({r.mode} mode; a diagnostic, not a test and not part of honest())")
    if r.mode != "none" and not any(d.code == "robust.not_applicable" for d in r.diagnostics):
        def f(x):
            return "n/a" if x is None else f"{x:.3g}"

        print(f"best: {r.best_cache_key} annualized Sharpe {f(r.best_sharpe_ann)} (in-sample)")
        print(f"plateau_score {f(r.plateau_score)}, median_retention {f(r.median_retention)}, "
              f"worst_retention {f(r.worst_retention)}, neighbours {r.n_found} of {r.n_slots}")
        for ax in r.axes:
            if ax.kind != "ordered" or r.mode == "scatter":
                continue
            for side, p in (("below", ax.lo), ("above", ax.hi)):
                if p is not None:
                    print(f"  {ax.name} {side}: value {p.value} Sharpe {f(p.sharpe_ann)} drop {f(p.drop)} z {f(p.z)}")
        print("z: iid approximation; ignores that the best was selected; can be very large when neighbours "
              "share returns; for scale only")
    for d in r.diagnostics:
        print(render_cli(d))
    return 0


def _command(a, s) -> int:
    if a.cmd == "prune":
        return _prune(a, s)
    if a.cmd == "verify":
        return _verify(a, s)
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
    if a.cmd == "robustness":
        return _robustness(a, s)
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
        ok = t[t.status == "ok"]
        res = Results(s, _ledger_ppy(s), data_hash=ok.iloc[-1]["data_hash"] if not ok.empty else None)
        n_ext = s.ledger.external_total()
        print(f"{a.study}: {len(t)} ledger rows, {res.n_trials() - n_ext} distinct trials, "
              f"{(t.status == 'failed').sum()} failed, {t.code_hash.nunique()} code version(s)")
        if (d := s.ledger.env_diagnostic()) is not None:
            print(render_cli(d))
        if n_ext:
            print(f"{n_ext} external trial(s) recorded; they count toward N")
        if (d := data_windows(*data_window_stats(t))) is not None:
            print(render_cli(d))
        print(t.tail(10)[["trial_id", "params", "status", "sharpe"]].to_string(index=False))
        if not ok.empty:
            ac1, vif = res.autocorrelation()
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
