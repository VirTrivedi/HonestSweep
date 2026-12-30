from __future__ import annotations

import argparse
import sys

from .ledger import home
from .study import Study


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="honestsweep")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ls")
    sh = sub.add_parser("show"); sh.add_argument("study")
    rp = sub.add_parser("report"); rp.add_argument("study"); rp.add_argument("-o", "--output", default="report.html")
    a = ap.parse_args(argv)
    if a.cmd == "ls":
        root = home()
        for p in sorted(root.glob("*/ledger.sqlite")) if root.exists() else []:
            s = Study.open(p.parent.name)
            print(f"{p.parent.name}\t{len(s.trials())} trials")
        return 0
    s = Study.open(a.study)
    t = s.trials()
    if a.cmd == "show":
        print(f"{a.study}: {len(t)} ledger rows, {t[['code_hash','params']].drop_duplicates().shape[0]} distinct trials, "
              f"{(t.status == 'failed').sum()} failed, {t.code_hash.nunique()} code version(s)")
        n_ext = s.ledger.external_total()
        if n_ext:
            print(f"{n_ext} external trial(s) recorded; they count toward N")
        print(t.tail(10)[["trial_id", "params", "status", "sharpe"]].to_string(index=False))
        return 0
    # report needs the data hash of the latest ok trial; reopen without data via ledger only
    from .results import Results
    ok = t[t.status == "ok"]
    if ok.empty:
        print("no successful trials", file=sys.stderr); return 1
    s._data_hash = ok.iloc[-1]["data_hash"]
    print(Results(s, int(s.ledger.get_meta("periods_per_year", 252))).report(a.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
