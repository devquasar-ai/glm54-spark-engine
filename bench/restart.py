#!/usr/bin/env python3
"""3.6 Conversations over a planned stop and start. THIS STOPS THE SERVER (twice): only when nobody uses it.

  bench/restart.py --stop 'ssh -n spark-1 glm54-run/glm54.sh stop' --start 'ssh -n spark-1 glm54-run/glm54.sh start' [--url URL]

A conversation with a long text and one with a picture are asked the same follow-up before and after each restart. The answers must
have the same tokens, and come from the kept cache. Needs DISK_GIB and KEEP_DAYS above 0 (their defaults).
"""
import argparse
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from client import Client, assistant, has, user, words  # noqa: E402
from smoke import invoice  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--stop", required=True)
p.add_argument("--start", required=True)
p.add_argument("--url", default=os.environ.get("BENCH_URL", "http://127.0.0.1:8000/v1"))
p.add_argument("--model", default="glm-5.4")
a = p.parse_args()
c = Client(a.url, a.model)

talks = [("long text", [user(f"Notes {int(time.time())}: {words(5, 9000)} The code is 48213. What is the code?")], "48213"),
         ("picture", [user(invoice(), f"({int(time.time())}) What is the invoice number?")], "70418")]
follow = []
for name, h, fact in talks:
    r = c.ask(h)
    h = h + [assistant(r.text), user("Say that again, then count to ten in words.")]
    c.ask(h)
    follow.append((name, h, fact, c.ask(h)))     # asked twice, so that both this and the later answers come from the cache
bad = 0
for n in (1, 2):
    t = time.time()
    subprocess.run(a.stop, shell=True, check=True, stdout=subprocess.DEVNULL)
    t1 = time.time()
    subprocess.run(a.start, shell=True, check=True, stdout=subprocess.DEVNULL)
    print(f"restart {n}: stop {t1 - t:.0f} s, start {time.time() - t1:.0f} s", flush=True)
    for name, h, fact, before in follow:
        r = c.ask(h)
        ok = not r.error and r.digest == before.digest and has(r.text, fact) and r.cached >= .9 * before.cached
        bad += not ok
        print("PASS" if ok else "FAIL", f"3.6 {name}: cached {r.cached} of {r.prompt} (before {before.cached}), first token {r.first:.1f} s, "
              f"same text: {r.digest == before.digest} {r.error}", flush=True)
sys.exit(bool(bad))
