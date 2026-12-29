"""4. Quality: does the engine change what the model can do? The same fixed questions every time, graded by program.

4.1 maths       GSM8K word problems: the number must be right
4.2 knowledge   MMLU-Pro, 14 fields (law, health, physics, economics, ...), up to ten choices
4.3 code        HumanEval: the model's function must pass the tests, run in a sandbox
4.4 discussion  conversations of four turns in five fields; every answer must hold given facts, later turns refer to earlier ones
Questions run 8 at a time. The scores of two versions differ by chance too: compare.py looks at the same question in both runs. Low
reasoning effort keeps it short; scores are for comparing versions, not with published results.
"""
import concurrent.futures as cf
import json
import os
import re

import sandbox
from client import assistant, has, user

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = {"quick": (8, 14, 8), "standard": (40, 140, 40), "full": (150, 210, 164)}  # maths, knowledge, code


def load(name):
    return json.load(open(os.path.join(HERE, "data", name + ".json")))


def maths(c, q):
    r = c.ask(q["q"] + "\n\nEnd your reply with a last line of the form 'Answer: <number>'.", max_tokens=4000)
    m = re.findall(r"Answer:\D{0,6}?(-?[\d,]*\.?\d+)", r.text.replace("*", ""))
    return r, bool(m) and abs(float(m[-1].replace(",", "")) - float(q["a"].replace(",", ""))) < 1e-6


def knowledge(c, q):
    opts = "\n".join(f"{'ABCDEFGHIJ'[k]}. {x}" for k, x in enumerate(q["choices"]))
    r = c.ask(f"{q['q']}\n\n{opts}\n\nEnd your reply with a last line of the form 'Answer: <letter>'.", max_tokens=6000)
    m = re.findall(r"Answer:\s*\(?([A-J])\b", r.text.replace("*", ""))
    return r, bool(m) and m[-1] == q["a"]


def code(c, q):
    r = c.ask("Complete this Python function. Reply with the whole program, imports included, in one code block.\n\n```python\n" + q["prompt"] + "```", max_tokens=6000)
    m = re.findall(r"```(?:python)?\n(.*?)```", r.text, re.S)
    if not m:
        return r, False
    # the prompt goes first: its imports and helper functions may be missing from the answer
    ok, _ = sandbox.run(q["prompt"] + "    pass\n\n" + max(m, key=len) + "\n\n" + q["test"] + f"\n\ncheck({q['entry']})\n")
    return r, ok


# field -> [(question, facts the answer must hold; a tuple: any one of them)]
TALKS = {
    "medicine": [
        ("A 58-year-old man has had crushing chest pain for 40 minutes; the ECG shows ST elevation in II, III and aVF. Which wall of the heart is affected and which artery is most likely blocked?", ["inferior", "right coronary"]),
        ("Which extra ECG leads would you record now, and why does the result change how you use nitrates?", [("V4R", "right-sided", "right sided"), "right ventric", ("preload", "hypotension", "blood pressure")]),
        ("The nearest hospital that can do an angioplasty is 3 hours away. What do you do about reperfusion, and what is the time limit you compare with?", [("fibrinoly", "thromboly"), "120"]),
        ("Sum up this case for a handover in at most 120 words, with the suspected artery.", ["inferior", ("right coronary", "RCA")])],
    "law": [
        ("In English contract law, what must be present for a contract to be formed? Name the elements and one leading case on consideration.", ["offer", "acceptance", "consideration", "intention"]),
        ("A shop displays a coat with a price tag of 10 pounds by mistake. A customer insists on buying it at that price. Must the shop sell? Name the case.", ["invitation to treat", ("Fisher v Bell", "Boots")]),
        ("Now suppose the shop had advertised: 'The first person in the queue on Saturday gets this coat for 10 pounds.' Is the answer different, and which case supports you?", ["unilateral", "Carlill"]),
        ("Write the advice to the shop for both situations in at most 150 words.", ["invitation to treat", "unilateral"])],
    "economics": [
        ("Country A makes 6 units of cloth or 3 of wine an hour, country B 2 of cloth or 2 of wine. Who has the absolute and who the comparative advantage in each good?", ["comparative", "opportunity cost"]),
        ("Between which terms of trade, in cloth per unit of wine, do both gain?", [("between 1 and 2", "1 and 2", "1 < ", "1 to 2")]),
        ("They trade at 1.5 cloth per wine. A moves 2 hours from wine to cloth and buys its lost wine from B. How much cloth does A gain compared with before?", ["3"]),
        ("Who inside country A could still lose from this trade, and which theorem describes it?", [("Stolper", "specific factors", "Heckscher")])],
    "physics": [
        ("A satellite moves in a circular orbit 400 km above the Earth. Estimate its speed and period. Show the formula.", [("7.67", "7.7", "7.66", "7.68", "7,67", "7,66"), ("92", "93")]),
        ("It meets a little air resistance. Does it get faster or slower as it loses height, and why is that not a contradiction?", [("faster", "speeds up", "increases"), ("potential", "virial")]),
        ("By how much does its clock differ from one on the ground per day, and which of the two relativistic effects is larger here?", [("slow", "behind"), ("special", "velocity", "kinematic"), "microsecond"]),
        ("And for a GPS satellite, which effect wins there, and what is the net difference per day?", [("general", "gravitational"), "38"])],
    "software": [
        ("Two threads run `if (!ready) { data = load(); ready = true; }` in C++ on plain variables, and other threads read data once ready is true. What can go wrong?", ["race", ("reorder", "undefined", "visib")]),
        ("Fix it with the least change if load() must run once only.", [("call_once", "mutex", "static")]),
        ("We now need a version where the readers never take a lock. Which memory orders do you use for the store and the load of ready, and why?", ["release", "acquire"]),
        ("A colleague suggests volatile instead. Answer in at most 100 words.", ["volatile", ("atomic", "not provide", "no ordering", "does not")])]}


def talk(c, item):
    """One conversation: [(turn, reply, facts missing)]"""
    field, turns = item
    h, got = [], []
    for i, (q, need) in enumerate(turns):
        h.append(user(q))
        r = c.ask(h, max_tokens=5000)
        got.append((i + 1, r, [n for n in need if not has(r.text, n)]))
        h.append(assistant(r.text or "-"))
    return field, got


def run(c, out, level):
    sizes = SIZES[level]
    with cf.ThreadPoolExecutor(8) as ex:
        for id, name, fn, data, n in (("4.1", "maths", maths, "gsm8k", sizes[0]), ("4.2", "knowledge", knowledge, "mmlu_pro", sizes[1]),
                                      ("4.3", "code", code, "humaneval", sizes[2])):
            if fn is code and not sandbox.AVAILABLE:
                out.add(id, name, None, "skipped: needs bubblewrap (bwrap) to run the model's programs safely")
                continue
            qs = load(data)[:n]
            res = list(ex.map(lambda q: fn(c, q), qs))
            out.data.setdefault("questions", {})[id] = [
                {"q": q.get("id", i), "field": q.get("field", name), "ok": ok, "digest": r.digest, "answer": r.text, "thinking": r.thinking, "error": r.error,
                 "finish": r.finish, "tokens": r.out} for i, (q, (r, ok)) in enumerate(zip(qs, res))]
            errors = sum(bool(r.error) for r, _ in res)
            out.add(id, name, None if not errors else False, f"{errors} requests failed" if errors else "", right=sum(ok for _, ok in res), of=n,
                    score=round(100 * sum(ok for _, ok in res) / n, 1), cut_off=sum(r.finish == "length" for r, _ in res),
                    tokens=round(sum(r.out for r, _ in res) / n))
        for field, got in ex.map(lambda t: talk(c, t), list(TALKS.items())[:2 if level == "quick" else None]):
            for turn, r, missing in got:
                out.add("4.4", f"discussion, {field} {turn}", not missing and not r.error, f"missing: {missing}" if missing else "", reply=r)
