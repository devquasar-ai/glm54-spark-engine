#!/usr/bin/env python3
"""Two runs side by side: compare.py OLD.json NEW.json [--all]

Shows tests that changed between pass and fail, speeds that moved by more than the usual spread, quality question by question, and
how many answers are word for word the same. --all: every number. Exit status 1: something got worse.
"""
import json
import math
import sys

UP = ("PP", "Gen", "total_Gen", "user_Gen", "cached_part", "tokens_per_step", "score", "found")       # more is better
DOWN = ("first_s", "all_done_s")                                                                                 # less is better
SPREAD = {"PP": .05, "Gen": .05, "total_Gen": .12, "user_Gen": .12, "first_s": .30, "all_done_s": .05}                   # what two equal versions may differ by


def rows(run):
    """Tests by id and name; the same name twice in a run gets a number."""
    d = {}
    for t in run["tests"]:
        k, i = (t["id"], t["name"]), 2
        while k in d:
            k, i = (t["id"], f"{t['name']} #{i}"), i + 1
        d[k] = t
    return d


def chance(better, worse):
    """How likely a split this uneven is when both versions are equally good (sign test)."""
    n, k = better + worse, max(better, worse)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n) if n else 1.0


def main():
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(files) != 2:
        sys.exit(__doc__)
    A, B = (json.load(open(f)) for f in files)
    for x, r in (("old", A), ("new", B)):
        print(f"{x}: {r['meta']['label']}, {r['meta']['date']}, level {r['meta']['level']}, effort {r['meta']['effort']}  {r['meta']['note']}")
    if any(A["meta"][k] != B["meta"][k] for k in ("level", "effort")):
        print("NOTE: the runs used different settings; only equal tests are compared")
    a, b, worse, same, both = rows(A), rows(B), [], 0, 0
    print("\nspeed and cache" + ("" if "--all" in sys.argv else " (changes beyond the usual spread are marked)"))
    for k in a:
        if k not in b:
            continue
        x, y = a[k], b[k]
        if x.get("digest") and y.get("digest"):
            both, same = both + 1, same + (x["digest"] == y["digest"])
        if x["ok"] is not False and y["ok"] is False:
            worse.append(f"{k[0]} {k[1]} fails now: {y['note']}")
        for m, v in x["metrics"].items():
            w = y["metrics"].get(m)
            if m not in UP + DOWN or not isinstance(w, (int, float)) or not v:
                continue
            ch = w / v - 1
            far = abs(ch) > SPREAD.get(m, .05) and not (m == "first_s" and abs(w - v) < .3)
            bad = far and (ch < 0) == (m in UP)
            if far or "--all" in sys.argv or m in ("PP", "Gen", "total_Gen", "all_done_s"):
                print(f"  {k[0]:4s} {k[1]:30s} {m:16s} {v:9.6g} -> {w:9.6g}  {100 * ch:+6.1f} %{'  WORSE' if bad else '  better' if far else ''}")
            if bad and m != "score":
                worse.append(f"{k[0]} {k[1]}: {m} {v:g} -> {w:g}")
    print("\nquality, the same questions in both runs")
    for id, qa in A.get("questions", {}).items():
        qb = {q["q"]: q for q in B.get("questions", {}).get(id, [])}
        pairs = [(q, qb[q["q"]]) for q in qa if q["q"] in qb]
        if not pairs:
            continue
        up, down = sum(y["ok"] and not x["ok"] for x, y in pairs), sum(x["ok"] and not y["ok"] for x, y in pairs)
        eq, p = sum(x["digest"] == y["digest"] for x, y in pairs), chance(up, down)
        print(f"  {id} {pairs[0][0]['field'] if id != '4.2' else 'knowledge':10s} {sum(x['ok'] for x, _ in pairs):4d} -> {sum(y['ok'] for _, y in pairs):4d} of {len(pairs)}"
              f"   only new right {up}, only old right {down} (by chance {100 * p:.0f} %)   same text {eq}")
        if down > up and p < .05:
            worse.append(f"{id}: {down} answers became wrong, {up} right")
    print(f"\nother answers that are word for word the same: {same} of {both}")
    fixed = [k for k in a if k in b and a[k]["ok"] is False and b[k]["ok"]]
    for k in fixed:
        print(f"passes now: {k[0]} {k[1]}")
    print("\nWORSE:" if worse else "\nnothing got worse")
    for w in worse:
        print("  " + w)
    sys.exit(bool(worse))


if __name__ == "__main__":
    main()
