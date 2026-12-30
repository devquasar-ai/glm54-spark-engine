# Working on this engine

For people and coding agents. What it is and how fast: [README.md](README.md). Installing: [docs/SETUP.md](docs/SETUP.md). Why it is built this way:
[docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md). `docs/upstream/` describes the engines this one comes from: other models, similar kernels, not always
true here.

Words: **rank** 0-3, one of the four Sparks; rank 0 serves. **PP** prompt processing, **Gen** token generation, both in tok/s. **Layer**, a layer of
weights (0-77, 78 is the draft layer, MTP). **Pass**, one run through a layer (0-105: layers 26-53 run twice). Weights are indexed by layer, caches by
pass. **Session**, a conversation with its KV cache. **Page**, 1,024 positions of the cache pool.

## Where things are

| | |
|---|---|
| `frontend/src/` (Rust) | HTTP API (`server.rs`), chat template and answer parser (`encoding.rs`), which session a prompt continues (`session.rs`), pictures (`vision.rs`), counters for a monitor (`metrics.rs`) |
| `engine/server/` | `main.cpp` options and startup; `serve.cpp` rank 0: sessions, cache pages, scheduler; `cmd.*` the commands to ranks 1-3 and the decode loops; `disk.*` SSD tier; `lookup.h` drafts from the text |
| `engine/model/` | `model.h` start here; `model.cu` a decode step; `prefill.cu` PP; `mtp.cu` drafts; `sample.cu`; `spec.h` how many drafts to check; `bind.cu` weights |
| `engine/attn/`, `engine/experts/` | the kernels. `shard_attn.*` is the attention over the split cache |
| `engine/comm/` | the ring: `ring.h`, `ring_dev.cuh`, the exchanges in `collectives.*` and `glmcoll.*`; `fleet.cpp` the cabling file |
| `engine/weights/` | `glm54.py` converts the checkpoint; `glw.h` the file format; `loader.*` |
| `tools/`, `bench/` | install, start and stop, tests; the standard test of a running server |

**A request:** `server.rs` renders and tokenises it, `session.rs` finds the conversation it continues, a SUBMIT frame (`server/protocol.h`) goes over a
Unix socket to rank 0. `serve.cpp` makes room (`place`), sends the new part as PP commands (`go`), then `run` decodes up to 16 requests together:
`next_run`, `entries`, `send_run`, `spec_loop` (`cmd.cpp`), `book`. Ranks 1-3 sit in `follow` (`cmd.cpp`) and make the same calls.

## Rules that must hold

1. **All four ranks make the same model and ring calls, in the same order, with the same arguments.** A rank that skips one hangs the others until the
   watchdog ends the process. If something can fail on one rank only (a file, a disk), let all ranks agree first (`on_all_ranks` in `cmd.cpp`).
   Decisions made on every rank (`pick_drafts`, `spec.h`, `lookup.h`) may use only values that are equal everywhere: no time, address or random number.
2. **Drafts never change the text,** only the speed. Every token is the main model's.
3. **A row's result does not depend on the other rows of its step.** Otherwise answers would depend on who else is using the server.
4. **Files of another form are refused, not misread.** Changing the weight file, the SSD index, the kept-session index or the socket protocol needs a new
   version or magic, on both sides (`glw.h` and `glw.py`; `protocol.h` and `protocol.rs`).
5. **`place` can move or drop sessions**, others than the one it places too. Do not hold a reference or a page number over it, and pin what must stay.
6. **Memory is shared by CPU and GPU** and nearly full: the pool takes what is left. New buffers must exist before `size_pool`, or fit the margins.
7. The SSDs have limited endurance: no writes that are not needed.
8. The server never fetches an address a client names. This is only the inference engine: a harness in front of it (a coding agent, a
   chat program) may fetch whatever its user wants and send the content, for example a picture as base64 data.

## Build and test

```
tools/test.sh                     # build, host tests, front end. No Spark needed. BUILD=dir picks the build folder
tools/test.sh --gpu DATA          # and the kernels on an RTX PRO 6000 (sm_120), with reference data (engine/attn/tests/gen_ref.py)
tools/comments_only.sh [REV]      # shows that a change touches comments only
```
On the Sparks (rank 0's Spark holds the repository):
```
tools/install.sh                  # build there and copy to all four; the running server keeps the old program until a restart
~/glm54-run/glm54.sh stop|start|status
bench/run.py LABEL; bench/compare.py OLD.json NEW.json      # bench/README.md
```

**What to run:** comments: `comments_only.sh`. Host code: `test.sh`. Server, model or kernels: `test.sh --gpu`, then `bench/` before and after, both from
an empty cache. SSD or stop and start: also `bench/restart.py`. A change that should not touch the arithmetic must give the same text in `bench/`;
if it does not, find out why before going on.

**Speed claims:** same prompts, both versions started in turn (old, new, old, new), at least two rounds. The machines' own speed moves by 3-4 % over
hours, for every version alike; in turns, runs agree within 1 %. Measure PP with prompts that are not in the cache.

**Never stop, restart or load-test a server somebody uses.** `glm54.sh status` and the last lines of `front.log` show the activity. An update loses the cached
conversations (they are read again), a plain stop and start keeps them.

## Traps

- `slot`: with paging, a batch's slot is the page a session's run starts at, not a session number.
- A kernel that posts to the ring from a buffer must not be followed by one that writes it before the bytes are out (`ring.h`; `engine/comm/tests/race_model.py`).
- Sums over ranks go in rank order, everywhere. Another order changes the last bits, and the ranks drift apart.
- Unknown options and fleet keys are errors on purpose: a typo must not leave a default.
- The kernels still take INT4, FP8 and BF16 experts from the upstream models. GLM-5.4 uses none of them; `test_experts` without `--fmt q4` has two failing checks in
  the INT4 format.
- Control words of the chat template (`<tool_call>`, `<|user|>`) are control tokens only where the template or the model puts them. The same letters in people's
  text carry an invisible mark from request to tokeniser (`frontend/src/plain.rs`): new text that enters a prompt must go through `guard`.

## Style

C++20 and CUDA, two spaces, lines up to about 150. A file starts with what it does, who uses it and what must stay true. Comments say why, in plain words,
and give the measurement when speed is the reason. Say what is true now, not how it got there: history belongs in git.
No keys, addresses, host names or user names in the repository.
