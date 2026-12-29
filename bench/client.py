"""What every part of the suite uses: the API client, the result list, generated text and pictures.

Only the standard library is needed; the picture tests also need Pillow. Requests are greedy (temperature 0), so the same
engine gives the same text again, and a changed text between two versions is worth a look.
"""
import base64
import hashlib
import io
import json
import random
import re
import subprocess
import time
import urllib.error
import urllib.request

WORDS = ("river stone lamp orchard violet engine harbor copper meadow signal winter basket thunder paper falcon mirror "
         "ladder pocket silver garden").split()


def words(seed, n):
    """n random words. The same seed gives the same text."""
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n))


def filler(seed, tokens):
    """Random words worth about this many tokens (1.17 a word in GLM-5.4's vocabulary)."""
    return words(seed, int(tokens / 1.17))


def user(*parts):
    """A user message from strings and pictures."""
    if len(parts) == 1 and isinstance(parts[0], str):
        return {"role": "user", "content": parts[0]}
    return {"role": "user", "content": [p if isinstance(p, dict) else {"type": "text", "text": p} for p in parts]}


def assistant(text):
    return {"role": "assistant", "content": text}


class Reply:
    """One answer: text, thinking, tool calls, token counts and times."""

    def __init__(self):
        self.text = self.thinking = self.finish = self.error = ""
        self.tools = []            # [(name, arguments as a dict, or as text if it is not JSON)]
        self.raw_tools = []        # as the API gave them, to send back
        self.prompt = self.cached = self.out = 0
        self.first = self.total = 0.0   # seconds to the first token, and to the end
        self.start = self.end = 0.0

    @property
    def gen(self):
        """Gen speed in tokens a second, from the first token to the last."""
        return (self.out - 1) / max(self.total - self.first, 1e-3) if self.out > 1 else 0.0

    @property
    def pp(self):
        """PP speed: the prompt tokens that were not cached, over the time to the first token."""
        return (self.prompt - self.cached) / self.first if self.first > 0 else 0.0

    @property
    def digest(self):
        """Names the whole answer: equal digests, equal text."""
        return hashlib.sha256(json.dumps([self.thinking, self.text, self.tools], sort_keys=True).encode()).hexdigest()[:12]


class Client:
    def __init__(self, url, model, key="", effort="low", log_cmd=""):
        self.url, self.model, self.key, self.effort, self.log_cmd = url.rstrip("/"), model, key, effort, log_cmd

    def http(self, path, body=None, timeout=3600):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        return urllib.request.urlopen(urllib.request.Request(self.url + path, body and json.dumps(body).encode(), h), timeout=timeout)

    def ask(self, messages, max_tokens=1500, stream=True, leave_after=None, **more):
        """Sends a conversation (or one string) and returns a Reply; a failure is in Reply.error, not an exception.
        leave_after: hang up after that many seconds, as a user does who closes the window."""
        if isinstance(messages, str):
            messages = [user(messages)]
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                "reasoning_effort": self.effort, "stream": stream, **more}
        if stream:
            body["stream_options"] = {"include_usage": True}
        r, calls, usage = Reply(), {}, {}
        r.start = t = time.time()

        def take(m):
            think = m.get("reasoning_content") or m.get("reasoning") or ""
            r.thinking += think
            r.text += m.get("content") or ""
            for k, c in enumerate(m.get("tool_calls") or []):
                e = calls.setdefault(c.get("index", k), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                e["id"] = c.get("id") or e["id"]
                for f in ("name", "arguments"):
                    e["function"][f] += c["function"].get(f) or ""
            return bool(think or m.get("content") or m.get("tool_calls"))
        try:
            with self.http("/chat/completions", body) as resp:
                if stream:
                    for line in resp:
                        if leave_after and time.time() - t > leave_after:
                            r.error = "left"
                            return r
                        if not line.startswith(b"data: {"):
                            continue
                        d = json.loads(line[6:])
                        usage = d.get("usage") or usage
                        if d.get("error"):
                            r.error = str(d["error"])[:300]
                        for c in d.get("choices", []):
                            if take(c["delta"]):
                                r.total = time.time() - t
                                r.first = r.first or r.total
                            r.finish = c.get("finish_reason") or r.finish
                else:
                    d = json.load(resp)
                    usage, c = d["usage"], d["choices"][0]
                    take(c["message"])
                    r.finish, r.first = c["finish_reason"], 0.0
                    r.total = time.time() - t
        except urllib.error.HTTPError as e:
            r.error = f"HTTP {e.code} " + e.read().decode(errors="replace")[:300]
        except Exception as e:  # a dropped connection, a time-out
            r.error = repr(e)[:300]
        r.end = time.time()
        r.raw_tools = [calls[k] for k in sorted(calls)]
        for c in r.raw_tools:
            a = c["function"]["arguments"]
            try:
                a = json.loads(a)
            except ValueError:
                pass
            r.tools.append((c["function"]["name"], a))
        r.prompt, r.out = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        r.cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        if not r.out and not r.error:
            r.error = "no answer"
        return r

    def drafts(self, reply):
        """The engine's own count for the request just answered: {accepted, tried, steps, per_step}, or None.
        Read from the engine's log with log_cmd; only right while nobody else uses the server."""
        if not self.log_cmd:
            return None
        for _ in range(3):
            log = subprocess.run(self.log_cmd, shell=True, capture_output=True, text=True, timeout=60).stdout
            for line in reversed(log.splitlines()[-40:]):
                m = re.search(r"prompt (\d+), reused.*?, (\d+) tokens, decode.*?drafts (\d+) of (\d+) accepted in (\d+) steps", line)
                if m and int(m[1]) == reply.prompt:
                    n, acc, tried, steps = (int(m[k]) for k in (2, 3, 4, 5))
                    return {"accepted": acc, "tried": tried, "steps": steps, "per_step": round(n / max(steps, 1), 2)}
            time.sleep(1)
        return None


class Results:
    """The list of results of a run, printed as they come and saved after each, so that a stopped run keeps what it has."""

    def __init__(self, path, meta):
        self.path, self.data = path, {"meta": meta, "tests": []}

    def add(self, id, name, ok=None, note="", reply=None, **metrics):
        """ok: True, False, or None for a pure measurement. metrics: numbers to compare between runs."""
        t = {"id": id, "name": name, "ok": ok, "note": note, "metrics": metrics}
        if reply is not None:
            t.update(digest=reply.digest, answer=reply.text, thinking=reply.thinking, tools=reply.tools)
            if reply.error:
                t["note"] = (note + " " + reply.error).strip()
        self.data["tests"].append(t)
        self.save()
        show = "  ".join(f"{k} {v:g}" if isinstance(v, (int, float)) else f"{k} {v}" for k, v in metrics.items())
        print(f"{'    ' if ok is None else 'PASS' if ok else 'FAIL'} {id:5s} {name:34s} {show}  {t['note']}".rstrip(), flush=True)
        return ok

    def save(self):
        with open(self.path, "w") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=1)


def numbers(s):
    """The whole numbers in a text, in order; thousands separators are ignored."""
    return [int(x) for x in re.findall(r"\d+", re.sub(r"(?<=\d),(?=\d{3}\b)", "", s))]


def has(text, *need):
    """True when every item is in the text, ignoring case and markdown. An item may be a tuple: any one of them."""
    t = re.sub(r"[*_`]", "", text).replace("\u2011", "-").replace("\u2019", "'").lower()
    return all(any(x.lower() in t for x in (n if isinstance(n, tuple) else (n,))) for n in need)


# ---- pictures ---------------------------------------------------------------------------------------------------

COLOURS = {"red": "#d62020", "green": "#1e9a3c", "blue": "#1f4fd8", "orange": "#ff8c00", "purple": "#7a1fa2"}


def font(size, bold=False):
    from PIL import ImageFont
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""), size)


def canvas(w, h):
    from PIL import Image, ImageDraw
    i = Image.new("RGB", (w, h), "white")
    return i, ImageDraw.Draw(i)


def as_part(image):
    """A picture as an API message part."""
    b = io.BytesIO()
    image.save(b, "PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}


def card(text):
    """A picture of one big word or number."""
    i, d = canvas(360, 200)
    d.text((180, 100), str(text), font=font(70, True), fill="black", anchor="mm")
    return as_part(i)
