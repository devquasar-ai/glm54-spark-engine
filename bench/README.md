# The standard test

One set of tests for every version of the engine, so that two versions can be compared. It talks to the running server over its API;
nothing here knows the engine's insides.

```
export BENCH_URL=http://SPARK:8000/v1
export BENCH_LOG_CMD='ssh -n SPARK tail -n 40 glm54-run/serve.log'      # for 2.3 only
bench/run.py before                     # the version that runs now
...install the change...
bench/run.py after --note "what changed"
bench/compare.py bench/results/before.json bench/results/after.json
```

Run it **only while nobody else uses the server**: other work spoils the speeds and the draft counts. Needs Python 3, Pillow for the
pictures, and bubblewrap (`bwrap`) for 4.3, which runs programs the model wrote in a sandbox.

| | What | How it is judged |
|---|---|---|
| **1 Basic use** | chat, streaming, other alphabets, describing a picture, OCR, several pictures, tool calls, the API's edges | known answers, pass or fail |
| **2.1 One user** | PP at 1K to 64K (full: 256K) prompts; Gen for a story, an explanation, facts, new code, edited code, a copy; Gen behind 64K | tok/s |
| **2.2 Many users** | 1, 2, 4, 8, 16 (full: 32) users starting together | total Gen, Gen per user, seconds to the first token |
| **2.3 Drafts (MTP)** | tokens a step and the share of right drafts for the texts of 2.1 | from the engine's log |
| | `sweep.sh`: Gen without drafts and with up to 1, 2, 3, ... of them. **Restarts the server** | tok/s; the text must not change |
| **3 KV cache** | five needles in a haystack of 8K, 32K, 120K (full: 500K); follow-ups; branches; eight conversations at once; full: back from the SSD | facts found, part of the prompt from the cache, the same tokens |
| | `restart.py`: conversations over a stop and start. **Stops the server twice** | the same tokens, from the cache |
| **4 Quality** | 4.1 maths, 4.2 knowledge in 14 fields, 4.3 code, 4.4 discussions in medicine, law, economics, physics, software | right answers; facts each answer must hold |

Levels: `--level quick` (about 6 minutes: does it work?), `standard` (under an hour: before a merge), `full` (hours: before a release).
`--only 1,2.1` runs parts.

## Comparing two versions properly

**Start both from an empty cache:** `glm54.sh stop; KEEP_DAYS=0 glm54.sh start`, then the run, at the same level. A prompt that is partly in
the cache is computed in other pieces than a new one, which changes the last bits of a few sums; that alone can change a word in
an answer, and a server that has been working for a while measured 3 % slower Gen than one just started.

## Reading a comparison

- **The same text is the strongest sign.** Requests are greedy, and a request's tokens do not depend on who shares its steps. A change that should not touch the arithmetic should give the same answers word for word.
- When the arithmetic did change, texts differ and single answers flip both ways by chance. `compare.py` therefore counts, over the same
  questions, how many only the old and how many only the new version got right, and says how likely such a split is by chance.
- Speeds: a change below about 5 % is within the usual spread; with many users look at `all_done_s`, the time until all have their answers, first. Repeat a run before believing a small gain.
- The scores compare versions of this engine. They use low reasoning effort and a part of the questions, so do not compare them with
  published results.

## Known limit

The model's own control words (`<tool_call>`, `<|user|>`, ...) inside a text are read as control tokens and left out of answers, also in
tool arguments. The tests do not use them.

## The questions

`data/gsm8k.json`: 150 questions of GSM8K (OpenAI, MIT). `data/mmlu_pro.json`: 15 of each of the 14 fields of MMLU-Pro (TIGER-Lab, MIT).
`data/humaneval.json`: HumanEval (OpenAI, MIT) in a fixed random order. The first questions of each list are used, so a smaller level is a
part of a larger one. The other tests were written for this suite.
