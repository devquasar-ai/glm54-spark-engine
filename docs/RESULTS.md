# Measured results

PP is prompt processing, Gen is token generation.

## Version 0.5.0

What is new since 0.4.0, and how it was checked (2026-12-29):

- **A conversation can grow to the whole cache.** Before, one larger than about half of it could be refused on its next turn and then be read again from the
  start. Checked on random pools (`engine/server/tests/pool_test.cpp`), on the Sparks with a small cache, and in use: a turn of a conversation of 303,369
  tokens took 303,183 from the cache, first token after 1.2 s.
- **Control words are ordinary text.** Files and messages that contain `</tool_call>`, `<think>` or `<|user|>` are read and written unchanged
  ([how](HOW-IT-WORKS.md#control-words-in-text)).
- **`GET /metrics`** for a monitor ([SETUP.md](SETUP.md)), and [`AGENTS.md`](../AGENTS.md) for people and agents who change the code.

The 27 basic and cache checks of the standard test pass, and 36 of 36 answers compared with the version before are word for word the same. Speed:
after the server code was split into smaller functions, PP and Gen were within 0.6 % of 0.4.0, both versions started in turn. The later changes do not
touch the model's computation; they were not measured in turn again.

## Version 0.4.0: the standard test

[`bench/`](../bench/README.md), standard level, 2026-12-29, low reasoning effort. All 52 checks pass.

| Quality | Right |
|---|---:|
| Maths: 40 problems of GSM8K | 39 |
| Knowledge: 140 questions of MMLU-Pro, 10 in each of 14 fields | 117 (83.6 %) |
| Code: 40 tasks of HumanEval, the programs run | 40 |
| Discussions in medicine, law, economics, physics and software, 20 answers | 20 |
| Five facts hidden in 8K, 32K and 118K tokens | 15 of 15 |

These are parts of the published question sets, for comparing versions of this engine and not with published scores.

| One user | |
|---|---:|
| PP, prompt of 1K / 4K / 16K / 63K tokens | 540 / 660 / 620 / 597 tok/s |
| Gen, story behind 63K tokens | 26 tok/s |

**Drafts:** Gen in tok/s with at most this many drafts a step (6 is the default). The text is the same in every column. The machines' own speed moves by 3-4 %
over hours, so smaller differences between separate runs mean nothing.

| | none | 1 | 2 | 3 | 6 | 12 |
|---|---:|---:|---:|---:|---:|---:|
| Story | 20.9 | 26.1 | 26.2 | 26.2 | 26.2 | 26.1 |
| Explanation | 21.0 | 28.6 | 31.3 | 31.5 | 31.4 | 31.4 |
| Facts | 21.1 | 29.9 | 34.3 | 35.0 | 35.5 | 35.5 |
| New code | 20.8 | 28.4 | 31.5 | 32.2 | 32.5 | 32.5 |
| Editing code | 20.7 | 49.0 | 47.0 | 48.4 | 46.5 | 46.2 |
| Copying text | 20.7 | 48.2 | 48.0 | 48.5 | 50.0 | 49.5 |

**Stop and start:** conversations, also with a picture, are back with the same text. Stop 3 s, start 19 s.

# Version 0.3.0

Measured on 2026-12-28 on four DGX Sparks in a ring, with the 4-bit weights and images enabled. "Before" is version 0.2.0, rebuilt and
run on the same Sparks with the same prompts. One start of the server differs from the next by 3-6 %, so smaller differences mean nothing.

## One user, by task

| Task | 0.2.0 | 0.3.0 | Gain |
|---|---:|---:|---:|
| Story, topic 1 (200 tokens) | 23.8 tok/s | 24.6 tok/s | +3 % |
| Story, topic 2 | 25.1 | 26.7 | +6 % |
| Story, topic 3 | 24.0 | 23.7 | -1 % |
| Story, topic 4 | 25.1 | 26.8 | +7 % |
| Story of 500 tokens | 24.0 | 25.5 | +6 % |
| Explanation | 26.7 | 30.0 | +12 % |
| List of facts | 30.7 | 36.5 | +19 % |
| New code | 28.7 | 33.6 | +17 % |
| Editing code | 40.4 | 47.3 | +17 % |
| Copying text | 42.1 | 49.7 | +18 % |

The engine drafts the next tokens and checks them together, so speed depends on how predictable the text is. Without drafts Gen is
about 21 tok/s, whatever the text.

Unchanged from 0.2.0: PP of a 4,096-token prompt (656 and 657 tok/s) and six conversations together (44.8 and 44.5 tok/s).

## Several users at once

Every user asks for a 200-token story, all at the same moment. "Together" counts from the first token of any user.

| Users | Each | Together | First token | All done |
|---:|---:|---:|---:|---:|
| 1 | 25.2 tok/s | 25.4 tok/s | 0.6 s | 8.5 s |
| 2 | 17.8 | 35.6 | 1.1 s | 12.3 s |
| 4 | 11.3 | 44.2 | 2.2 s | 20.3 s |
| 8 | 7.2 | 49.3 | 4.3 s | 36.8 s |
| 16 | 3.6 | 51.1 | 8.3 s | 63.6 s |
| 23 | 2.7 | 50.7 | 12.1 s | 94.9 s |
| 32 | 1.8 | 52.4 | 16.4 s | 127.8 s |

The same with prompts of about 700 tokens:

| Users | Each | Together | First token | All done |
|---:|---:|---:|---:|---:|
| 1 | 25.6 tok/s | 25.7 tok/s | 1.6 s | 9.4 s |
| 2 | 17.7 | 35.2 | 3.2 s | 14.6 s |
| 4 | 10.6 | 41.7 | 6.4 s | 25.3 s |
| 8 | 6.4 | 39.7 | 12.5 s | 46.5 s |
| 16 | 3.6 | 41.5 | 24.9 s | 80.1 s |
| 23 | 2.6 | 39.9 | 35.7 s | 119.9 s |
| 32 | 1.8 | 40.6 | 49.7 s | 163.8 s |

No request failed at any level. Prompts are read one after another, so a short question waits while a long prompt is being read.

**Stress test:** 16 users for 216 s, mixing conversations, sums, pictures, tool calls, 8,000-word prompts and clients that disconnect.
80 answers, none wrong, no errors. The first token took 12-39 s (medians by kind of request), 55 s at most. GPUs reached 77 °C.

## Long conversations

One conversation of eight questions on each text:

| Text | Tokens | Right | First answer | Follow-ups, first token |
|---|---:|---:|---:|---:|
| Source code, 90 files | 397,974 | 7 of 8 | 760 s (523 tok/s) | 0.9-3.3 s |
| Reference books | 420,102 | 7 of 8 | 813 s (517 tok/s) | 0.9-3.3 s |

At that length Gen is still 25-31 tok/s.
- **Code:** the missed question was a planted bug. The model found the line and the cause, but its fix was incomplete, also with only 59,000 tokens.
- **Books:** the missed question contradicted itself, because the test changed only one of two related figures. The model pointed that out.
  With both changed, and that book alone (93,000 tokens), it answered correctly.

## Pictures

| Test | Right |
|---|---:|
| Questions about one picture | 6 of 6 |
| Finding one picture among 5, 10 or 20 | 82 of 82 |
| Recognising two identical pictures | 8 of 8 |
| Mixed conversations with several pictures, four sets | 82 of 88 |

Of the six misses in the mixed set, four were wrong expectations in the test, which was then corrected. The other two were the model's: one
wrong lookup among 20 pictures, and one identical pair called different.

## API and tools

17 of 18 checks pass: streaming, tool calls, cancelled requests and invalid input among them. The one that failed, `</tool_call>` as
text in a tool argument, passes since control words in text are read as letters.

## Not measured yet

A standard quality benchmark against vLLM with the same weights. The numerical comparison with the original model is in
[HOW-IT-WORKS.md](HOW-IT-WORKS.md#checks-against-the-original).
