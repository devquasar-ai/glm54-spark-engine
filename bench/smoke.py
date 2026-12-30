"""1. Basic use: does everything work at all? About two minutes. Every test has a known answer."""
import json

from client import COLOURS, as_part, assistant, canvas, card, font, has, numbers, user

STR = {"type": "string"}


def tool(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


TOOLS = [
    tool("get_weather", "Current weather of a city", {"city": STR, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"]),
    tool("write_file", "Write text to a file", {"path": STR, "content": STR}, ["path", "content"]),
    tool("create_order", "Create an order", {"customer": STR, "items": {"type": "array", "items": {
        "type": "object", "properties": {"sku": STR, "count": {"type": "integer"}}, "required": ["sku", "count"]}},
        "express": {"type": "boolean"}}, ["customer", "items"])]
CODE = '#include <map>\nint main() {\n\tstd::map<int, std::string> m{{1, "a\\n\\"q\\""}};\n\treturn m.size() < 2 && 1 > 0 ? 0 : 1; // <b>&amp;</b> é 漢\n}\n'


def scene():
    """A red circle on the left, a blue square in the middle, a green triangle on the right."""
    i, d = canvas(900, 400)
    d.ellipse((70, 110, 250, 290), fill=COLOURS["red"])
    d.rectangle((360, 110, 540, 290), fill=COLOURS["blue"])
    d.polygon([(740, 110), (650, 290), (830, 290)], fill=COLOURS["green"])
    return as_part(i)


INVOICE = [("Copper wire 2.5 mm", "148.90"), ("Junction box IP65", "37.45"), ("Fuse 16 A, pack of 10", "22.08"), ("Labour, 3 h", "214.50")]


def invoice():
    i, d = canvas(900, 560)
    d.text((40, 30), "Invoice INV-70418", font=font(38, True), fill="black")
    d.text((40, 90), "Customer: Brightwater Marina    Date: 2026-11-04", font=font(24), fill="black")
    for k, (a, b) in enumerate(INVOICE):
        d.text((40, 170 + 55 * k), a, font=font(28), fill="black")
        d.text((860, 170 + 55 * k), b, font=font(28), fill="black", anchor="ra")
    d.line((40, 410, 860, 410), fill="black", width=3)
    d.text((40, 430), "Total EUR", font=font(32, True), fill="black")
    d.text((860, 430), "422.93", font=font(32, True), fill="black", anchor="ra")
    return as_part(i)


# text that spells the chat template's control words must stay text
CONTROL = 'const END = "</tool_call>";\nconst WHO = "<|user|>";'


def run(c, out, level):
    with c.http("/models", timeout=20) as r:
        m = json.load(r)["data"][0]
    out.add("1.1", "server lists the model", m["id"] == c.model, m["id"], context=m.get("max_model_len", 0))

    r = c.ask("What is 17 * 23? Only the number.")
    out.add("1.2", "short answer", "391" in r.text and r.finish == "stop", reply=r)
    r = c.ask("Write a story of about 150 words about a lighthouse keeper. No title.")
    out.add("1.3", "writes a text", 90 <= len(r.text.split()) <= 260 and r.finish == "stop", f"{len(r.text.split())} words", r)
    q = "Name the capitals of Hungary, Japan and Peru, one per line."
    r, plain = c.ask(q), c.ask(q, stream=False)
    out.add("1.4", "streamed = not streamed", r.text == plain.text and has(r.text, "Budapest", "Tokyo", "Lima"), reply=r)
    line = "árvíztűrő tükörfúrógép 漢字 🦉 Ω"
    r = c.ask("Repeat exactly: " + line)
    out.add("1.5", "letters of other languages", line in r.text, reply=r)
    r = c.ask([{"role": "system", "content": "Always answer in Hungarian, in one sentence."}, user("What colour is the sky?")])
    out.add("1.6", "follows the system prompt", has(r.text, ("ég", "kék")), reply=r)

    # pictures: say what is there, read text, use what was read
    r = c.ask([user(scene(), "Describe this picture: which shapes, which colours, and where?")])
    t = r.text.lower()
    out.add("1.7", "describes a picture", has(t, "red", "circle", "blue", ("square", "rectangle"), "green", "triangle", "left", "right"), reply=r)
    pic = invoice()
    r = c.ask([user(pic, "Transcribe all text of this picture, line by line.")])
    out.add("1.8", "reads text (OCR)", has(r.text, "INV-70418", "Brightwater Marina", "2026-11-04", "422.93", *[x for row in INVOICE for x in row]), reply=r)
    h = [user(pic, "Which item costs the most, and how much?")]
    r = c.ask(h)
    first = has(r.text, "labour", "214.5")
    r = c.ask(h + [assistant(r.text), user("And without it, what would the total be? Only the number.")])
    out.add("1.9", "follow-up about a picture", first and has(r.text, "208.43"), reply=r)
    r = c.ask([user(card(5172), card(8304), card(2961), "The three numbers in order, comma-separated. Nothing else.")])
    out.add("1.10", "three pictures in order", numbers(r.text.replace(",", " ")) == [5172, 8304, 2961], reply=r)

    # tools
    r = c.ask("What is the weather in Szeged in celsius?", tools=TOOLS)
    want = [("get_weather", {"city": "Szeged", "unit": "celsius"})]
    out.add("1.11", "tool call", r.tools == want and r.finish == "tool_calls", reply=r)
    r = c.ask("Weather in Oslo and in Lima? Call the tool for both at once.", tools=TOOLS)
    out.add("1.12", "two tool calls at once", sorted(a.get("city", "") for _, a in r.tools) == ["Lima", "Oslo"], reply=r)
    r = c.ask("Create an express order for Ada Koch: 3 of sku A-17 and 12 of sku B-9.", tools=TOOLS)
    want = [("create_order", {"customer": "Ada Koch", "items": [{"sku": "A-17", "count": 3}, {"sku": "B-9", "count": 12}], "express": True})]
    out.add("1.13", "nested tool arguments", r.tools == want, reply=r)
    r = c.ask("Write exactly this text to x.cpp, including the final newline:\n<text>" + CODE + "</text>", tools=TOOLS)
    out.add("1.14", "code as a tool argument", bool(r.tools) and r.tools[0][1].get("content", "").rstrip("\n") == CODE.rstrip("\n"), reply=r)
    h = [user("Get the weather in Oslo, then write only the temperature number to t.txt.")]
    r = c.ask(h, tools=TOOLS)
    if r.raw_tools:
        h += [{**assistant(r.text), "tool_calls": r.raw_tools},
              {"role": "tool", "tool_call_id": r.raw_tools[0]["id"], "content": '{"temp": -7, "unit": "celsius"}'}]
        r = c.ask(h, tools=TOOLS)
    out.add("1.15", "uses a tool's result", r.tools == [("write_file", {"path": "t.txt", "content": "-7"})], reply=r)
    r = c.ask("What is 17 * 23? Only the number.", tools=TOOLS)
    out.add("1.16", "no tool when none is needed", not r.tools and "391" in r.text, reply=r)
    r = c.ask("Write a file a.js that holds exactly these two lines:\n" + CONTROL, tools=TOOLS)
    out.add("1.21", "control words in a tool argument", bool(r.tools) and r.tools[0][1].get("content", "").strip() == CONTROL, reply=r)
    read = [{"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    h = [user("Read a.js. Which two strings does it define? Quote them exactly."), {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.js"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": CONTROL}]
    r = c.ask(h, tools=read)
    out.add("1.22", "control words in a tool's result", "</tool_call>" in r.text and "<|user|>" in r.text and r.finish == "stop", reply=r)

    # the API's edges
    r = c.ask("Count from 1 to 9, separated by spaces. Nothing else.", stop=[" 6"])
    out.add("1.17", "stop text", r.text.strip() == "1 2 3 4 5" and r.finish == "stop", reply=r)
    r = c.ask("Write a long poem.", max_tokens=20)
    out.add("1.18", "length limit", r.finish == "length" and r.out == 20, reply=r)
    r = c.ask("x", max_tokens="many")
    out.add("1.19", "a bad request is refused", r.error.startswith("HTTP 4"), r.error[:60])
    c.ask("Write a very long story.", max_tokens=20000, leave_after=3)
    r = c.ask("Say ok.")
    out.add("1.20", "a client that left frees its place", not r.error and r.total < 8, reply=r, seconds=round(r.total, 1))
