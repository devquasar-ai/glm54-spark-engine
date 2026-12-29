"""3. The KV cache: is what was read still there, is it the right one, and does it save time?

3.1 needles     facts hidden at several depths of a long text (a needle in a haystack), asked all at once
3.2 follow-up   the next question reuses the cache, and one more time gives the same tokens
3.3 branches    two continuations of one conversation do not disturb each other
3.4 many        conversations at the same time, each with a code of its own: nobody gets another's
3.5 SSD (full)  conversations pushed out of memory come back from the SSD with the same tokens. Reads as much text as the
                pool holds: about 20 minutes
A stop and start of the server is tested by restart.py, because it interrupts everybody.
"""
import concurrent.futures as cf
import random

from client import assistant, filler, has, user

CITIES = ["Lisbon", "Oslo", "Cairo", "Quito", "Seoul"]
NAMES = ["TAMARIND", "QUARTZ", "PELICAN", "SAFFRON", "BOBSLED", "MARZIPAN", "OBSIDIAN", "LANTERN", "WALNUT", "GONDOLA"]


def haystack(seed, tokens):
    """A text of about `tokens` tokens with a code word for each city: the first at the very start, the last at the very end."""
    r = random.Random(seed)
    code = dict(zip(CITIES, r.sample(NAMES, len(CITIES))))
    piece, parts = tokens // (len(CITIES) - 1), []
    for i, city in enumerate(CITIES):
        parts.append(f"The code word for {city} is {code[city]}.")
        if i < len(CITIES) - 1:
            parts.append(filler(seed + i, piece) + ".")
    return f"Text {seed}: " + " ".join(parts), code


def run(c, out, level):
    new = lambda: random.randrange(10**8, 10**9)
    last = None
    for n in {"quick": [8000], "standard": [8000, 32000, 120000], "full": [8000, 32000, 120000, 500000]}[level]:
        text, code = haystack(new(), n)
        h = [user(text + "\n\nWhat are the code words for " + ", ".join(CITIES) + "? One line each.")]
        r = c.ask(h)
        found = [x for x in CITIES if has(r.text, code[x])]
        out.add("3.1", f"5 needles in {n // 1000}K", len(found) == 5 and not r.error,
                "" if len(found) == 5 else f"missed: {[x for x in CITIES if x not in found]} {r.error}", found=len(found), prompt=r.prompt, PP=round(r.pp, 1))
        last = (h + [assistant(r.text)], code, r)
    h, code, first = last
    q = h + [user("Once more, only the word for Seoul.")]
    a = c.ask(q)
    out.add("3.2", "follow-up uses the cache", a.cached >= .95 * first.prompt and has(a.text, code["Seoul"]), a.error,
            cached_part=round(a.cached / max(a.prompt, 1), 3), first_s=round(a.first, 2))
    b, b2 = c.ask(q), c.ask(q)
    out.add("3.2", "asked again: the same tokens", b.digest == b2.digest and not b.error, b.error, cached_part=round(b.cached / max(b.prompt, 1), 3))
    x = c.ask(h + [user("Only the word for Oslo.")])
    y = c.ask(q)
    out.add("3.3", "branches keep apart", has(x.text, code["Oslo"]) and not has(x.text, code["Seoul"]) and y.digest == b.digest, x.error or y.error)

    n = 4 if level == "quick" else 8
    talks = []
    for i in range(n):
        s = new()
        talks.append((str(s)[:6], [user(f"My code is {str(s)[:6]}. {filler(s, 1700)}. Say only: noted.")]))

    def talk(t):
        code, h = t
        for _ in range(3):
            r = c.ask(h)
            h = h + [assistant(r.text or "noted"), user("What is my code? Only the number.")]
        return code in r.text, r.error
    with cf.ThreadPoolExecutor(n) as ex:
        got = list(ex.map(talk, talks))
    out.add("3.4", f"{n} conversations at once", all(g for g, _ in got), next((e for _, e in got if e), ""), right=sum(g for g, _ in got), of=n)

    if level == "full":
        for k in range(5):       # 5 x 120K tokens: more than the pool holds
            s = new()
            c.ask(f"Notes {s}: {filler(s, 120000)}.\nSay only: noted.", max_tokens=8)
        z = c.ask(q)
        out.add("3.5", "back from the SSD", z.digest == b.digest and z.cached >= .95 * first.prompt, z.error, first_s=round(z.first, 2),
                cached_part=round(z.cached / max(z.prompt, 1), 3))
