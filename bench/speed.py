"""2. Performance. PP (prompt processing) and Gen (token generation) of one user, then many users at once, then the drafts.

2.1 one user      PP by prompt length, Gen by kind of text, Gen behind a long prompt
2.2 many users    1, 2, 4, ... users who all start together, each with a prompt of its own
2.3 drafts (MTP)  how many drafts were right, by kind of text. The gain from drafts, and the best number of them, need restarts
                  with other options: sweep.sh
Run it only while nobody else uses the server. Prompts that measure PP start with a new number, so that no cache helps.
"""
import concurrent.futures as cf
import os
import random
import statistics as st

from client import assistant, filler, user

PAGE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "page.html")).read()
TASKS = [  # name, prompt, tokens to write. From hard to guess to easy to guess for the drafts
    ("story", "Tell a long story about a lighthouse keeper who collects lost sounds.", 300),
    ("explanation", "Explain in detail how a heat pump works.", 300),
    ("facts", "List the planets of the solar system with one line of facts each.", 300),
    ("new code", "Write a Python class for an LRU cache with a time limit per entry, with tests.", 400),
    ("edit code", "Page:\n" + PAGE + '\nRename the page title and the heading to "Pier log", then give the whole page back, nothing else.', 700),
    ("copy", "Page:\n" + PAGE + "\nRepeat the page above exactly, nothing else.", 700)]
TOPICS = ["a mountain rescue", "a clockmaker", "a night train", "a desert garden", "a deep-sea lab", "a chess final", "a lost letter", "a paper factory"]


def nonce():
    return random.randrange(10**8, 10**9)


def single(c, out, level):
    for n in {"quick": [1000, 4000], "standard": [1000, 4000, 16000, 64000], "full": [1000, 4000, 16000, 64000, 256000]}[level]:
        runs = []
        for _ in range(3 if n <= 4000 else 1):
            s = nonce()
            runs.append(c.ask(f"Notes {s}: {filler(s, n)}.\nHow many notes are there? One word.", max_tokens=8))
        r = max(runs, key=lambda x: x.pp)      # the least disturbed run
        out.add("2.1", f"PP, {n // 1000}K prompt", None if not r.error else False, r.error, PP=round(r.pp, 1), first_s=round(r.first, 2), prompt=r.prompt)
    for name, prompt, n in TASKS:
        runs = [c.ask(prompt, max_tokens=n) for _ in range(1 if level == "quick" else 2)]
        r = max(runs, key=lambda x: x.gen)
        d = c.drafts(runs[-1])
        out.add("2.1", f"Gen, {name}", None if not r.error else False, reply=r, Gen=round(r.gen, 1), tokens=r.out)
        if d:
            out.add("2.3", f"drafts, {name}", tokens_per_step=d["per_step"], drafts_right=round(d["accepted"] / max(d["tried"], 1), 3),
                    drafts_per_step=round(d["tried"] / max(d["steps"], 1), 2))
    if level != "quick":
        s = nonce()
        h = [user(f"Notes {s}: {filler(s, 64000)}.\nSay only: noted.")]
        r = c.ask(h)
        r = c.ask(h + [assistant(r.text), user(TASKS[0][1])], max_tokens=300)
        out.add("2.1", "Gen, story behind 64K", None if not r.error else False, r.error, Gen=round(r.gen, 1), first_s=round(r.first, 2), cached=r.cached)


def users(c, out, level):
    for n in {"quick": [1, 4], "standard": [1, 2, 4, 8, 16], "full": [1, 2, 4, 8, 16, 32]}[level]:
        # few users: whether two prompts arrive together or just after each other changes the figures, so the middle one of three runs
        runs = sorted((group(c, n) for _ in range(3 if n in (2, 4) and level != "quick" else 1)), key=lambda x: x[1].get("all_done_s", 1e9))
        failed, m = runs[len(runs) // 2]
        failed = failed or next((f for f, _ in runs if f), "")
        out.add("2.2", f"{n} users", not failed, failed, **m)


def group(c, n):
    """n users who start together: (what failed, the figures)"""
    s = nonce()
    ask = [f"Notes {s + i}: {filler(s + i, 700)}.\nIgnore the notes. Write a long story about {TOPICS[i % 8]}." for i in range(n)]
    with cf.ThreadPoolExecutor(n) as ex:
        rs = list(ex.map(lambda q: c.ask(q, max_tokens=200), ask))
    ok = [r for r in rs if not r.error]
    if not ok:
        return rs[0].error, {}
    # total Gen counts from when half of the users had their first token: one who gets it early would stretch the time
    t0, t1, first = min(r.start for r in ok), max(r.end for r in ok), st.median(r.start + r.first for r in ok)
    return "" if len(ok) == n else f"{n - len(ok)} failed: {next(r.error for r in rs if r.error)}", dict(
        total_Gen=round(sum(r.out for r in ok) / (t1 - first), 1), user_Gen=round(st.median(r.gen for r in ok), 1),
        first_s=round(st.median(r.first for r in ok), 1), first_max_s=round(max(r.first for r in ok), 1), all_done_s=round(t1 - t0, 1))


def run(c, out, level):
    single(c, out, level)
    users(c, out, level)
