#!/usr/bin/env python3
"""The standard test of the server. bench/README.md says what is tested and how to read the numbers.

  bench/run.py LABEL [--level quick|standard|full] [--only 1,2.1,...] [--url URL] [--key-file FILE] [--log-cmd CMD]

Writes bench/results/LABEL.json. Then: bench/compare.py results/OLD.json results/NEW.json
--log-cmd  prints the end of the engine's log, e.g. 'ssh -n spark-1 tail -n 40 glm54-run/serve.log'; needed for 2.3 (drafts)
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cache  # noqa: E402
import client  # noqa: E402
import quality  # noqa: E402
import smoke  # noqa: E402
import speed  # noqa: E402

PARTS = {"1": ("basic use", smoke.run), "2": ("performance", speed.run), "2.1": ("one user", speed.single), "2.2": ("many users", speed.users),
         "3": ("KV cache", cache.run), "4": ("quality", quality.run)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("label")
    p.add_argument("--level", choices=("quick", "standard", "full"), default="standard")
    p.add_argument("--only", default="1,2,3,4")
    p.add_argument("--url", default=os.environ.get("BENCH_URL", "http://127.0.0.1:8000/v1"))
    p.add_argument("--model", default="glm-5.4")
    p.add_argument("--effort", default="low", choices=("low", "high", "max"))
    p.add_argument("--key-file")
    p.add_argument("--log-cmd", default=os.environ.get("BENCH_LOG_CMD", ""))
    p.add_argument("--note", default="", help="what is being tested, e.g. the commit")
    a = p.parse_args()
    parts = a.only.split(",")
    if any(x not in PARTS for x in parts):
        p.error(f"--only: any of {', '.join(PARTS)}")
    c = client.Client(a.url, a.model, open(a.key_file).read().strip() if a.key_file else "", a.effort, a.log_cmd)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results", a.label + ".json")
    if os.path.exists(path):
        p.error(f"{path} exists: take another label")
    out = client.Results(path, {"label": a.label, "level": a.level, "parts": a.only, "effort": a.effort, "note": a.note,
                                "date": time.strftime("%Y-%m-%d %H:%M")})
    t0 = time.time()
    for x in parts:
        t = time.time()
        print(f"== {x} {PARTS[x][0]}", flush=True)
        try:
            PARTS[x][1](c, out, a.level)
        except Exception as e:  # one broken part must not hide the others
            out.add(x, "the part stopped", False, repr(e)[:200])
        print(f"   {time.time() - t:.0f} s", flush=True)
    bad = [t for t in out.data["tests"] if t["ok"] is False]
    out.data["meta"]["seconds"] = round(time.time() - t0)
    out.save()
    print(f"\n{sum(t['ok'] is True for t in out.data['tests'])} passed, {len(bad)} failed, {time.time() - t0:.0f} s; {path}")
    for t in bad:
        print(f"  FAIL {t['id']} {t['name']}: {t['note']}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
