#!/usr/bin/env python3
"""Set the reproduced values against the published ones, claim by claim.

    python analysis/release/compare_values.py <published.csv> <reproduced.csv> <out.csv>
    python analysis/release/compare_values.py --selftest

Both files have the columns claim_id and value. Every published claim is listed: reproduced and
equal, reproduced and different, or not reproduced (its producer reads data the deposit does not
hold; the README says which and why). Values are compared as the text the registry writes, so equal
means equal to the last digit. Exits 1 when a reproduced value differs.
"""

import csv
import sys
import tempfile
from pathlib import Path


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    ids = [r["claim_id"] for r in rows]
    if len(set(ids)) != len(ids):
        sys.exit(f"refusing: {path} repeats a claim_id")
    return {r["claim_id"]: r["value"] for r in rows}


def compare(published, reproduced):
    out = []
    for cid, pub in published.items():
        if cid not in reproduced:
            out.append((cid, pub, "", "not reproduced"))
        else:
            out.append((cid, pub, reproduced[cid], "equal" if reproduced[cid] == pub else "DIFFERS"))
    return out


def report(rows, out_path):
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["claim_id", "published", "reproduced", "result"])
        w.writerows(rows)
    width = max(len(r[0]) for r in rows)
    print(f"{'claim_id':<{width}}  {'published':>22}  {'reproduced':>22}  result")
    for cid, pub, rep, res in rows:
        print(f"{cid:<{width}}  {pub:>22}  {rep:>22}  {res}")
    n = {k: sum(r[3] == k for r in rows) for k in ("equal", "DIFFERS", "not reproduced")}
    print(f"\n{len(rows)} published claims: {n['equal']} reproduced exactly, {n['DIFFERS']} different, "
          f"{n['not reproduced']} not reproduced from the deposit")
    return n["DIFFERS"]


def selftest():
    rows = compare({"a": "1", "b": "2.5000", "c": "x"}, {"a": "1", "b": "2.5", "z": "9"})
    ok = rows == [("a", "1", "1", "equal"), ("b", "2.5000", "2.5", "DIFFERS"), ("c", "x", "", "not reproduced")]
    with tempfile.TemporaryDirectory() as tmp:
        bad = report(rows, Path(tmp) / "out.csv")
        ok &= bad == 1 and (Path(tmp) / "out.csv").read_text().count("\n") == 4
    print(f"=== {'all passed' if ok else 'FAILED'} ===")
    return ok


def main():
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(0 if selftest() else 1)
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    published, reproduced = read(sys.argv[1]), read(sys.argv[2])
    sys.exit(1 if report(compare(published, reproduced), sys.argv[3]) else 0)


if __name__ == "__main__":
    main()
