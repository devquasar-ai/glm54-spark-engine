# GLM-5.4 engine for four DGX Sparks

A C++/CUDA inference engine that runs [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) on four DGX Sparks connected in a ring, with an
OpenAI-compatible API. It uses the 4-bit weights of
[DevQuasar/zai-org.GLM-5.4-NVFP4](https://huggingface.co/DevQuasar/zai-org.GLM-5.4-NVFP4).

> **Experimental.** It is tested on one set of four DGX Sparks, and a standard quality benchmark against vLLM is still to be done.
> See [docs/RESULTS.md](docs/RESULTS.md) for what has been measured.

It is built on the engines published in
**[MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks)**, which gave us
the idea and most of the foundation: the ring communication, the expert kernels, the server and the front end. That work goes back to
[Andy Shu's dsgx10](https://github.com/blaesus/dsgx10) and [Patrick Moorhead's pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4). See
[CREDITS.md](CREDITS.md) for everyone involved.

## Speed

Measured on the same four Sparks as our [vLLM recipe](https://github.com/devquasar-ai/spark-vllm-recipes):

| | This engine | vLLM recipe |
|---|---:|---:|
| Token generation (Gen), one user, with drafts | 24-27 tok/s for stories, 30-36 for explanations and code, 39-50 when copying text | 21.5 tok/s |
| Gen, one user, without drafts | 21 tok/s | 12.3 tok/s |
| Prompt processing (PP), prompt of about 4,000 tokens | about 660 tok/s | about 330 tok/s |
| PP, prompt of about 505,000 tokens | 525 tok/s (16 min) | not possible (262,144 at most) |
| Longest conversation | 524,288 tokens | 262,144 tokens |
| Start | about 25 s | about 6 min |

Several users at once, short prompts, 200 tokens each. The vLLM figures come from another set of prompts, so compare them roughly:

| Users | Each | Together | vLLM together |
|---:|---:|---:|---:|
| 1 | 25.2 tok/s | 25.4 tok/s | 12.8 tok/s |
| 2 | 17.8 | 35.6 | 19.2 |
| 4 | 11.3 | 44.2 | 25.8 |
| 8 | 7.2 | 49.3 | 36.6 |
| 16 | 3.6 | 51.1 | 47.1 |
| 32 | 1.8 | 52.4 | 62.2 |

With about 30 users or more, vLLM produces more in total.

All measurements, by task, number of users, conversation length and pictures: [docs/RESULTS.md](docs/RESULTS.md).

## What it does

### Long conversations and a large cache
- **512K context:** one conversation can be up to 524,288 tokens long. Five words hidden in a 505,000-token prompt were all found.
- **KV cache split over the four Sparks:** each Spark keeps a quarter of every conversation instead of a full copy, in 4-bit. A token takes
  about 11 KB on each Spark, for all 106 layer passes.
- **Idle conversations move to SSD:** when memory runs short they are written to SSD instead of being dropped, and come back in about a
  second instead of being read again.
- **Kept over a stop and start:** `glm54.sh stop` writes the conversations in memory to SSD too, and the next start finds them all again.
  Those unused for 7 days are dropped (`KEEP_DAYS`).
- **Follow-ups reuse the cache:** in a 212,000-token conversation the first token came after 0.2 s.

| Where | Holds | Size |
|---|---|---|
| KV cache in memory, shared by all conversations | about 570,000-600,000 tokens | about 5.8 GiB on each Spark |
| KV cache on SSD | about 6.3 million tokens | 64 GiB on each Spark, 256 GiB in all (`DISK_GIB`) |
| Encoded pictures on SSD | about 550 screenshots of 1,200 x 1,000 | 10 GiB on the first Spark (`IMAGE_GIB`) |

Both SSD limits can be changed: [docs/SETUP.md](docs/SETUP.md).

### Pictures
- Pictures in messages and in tool results, such as an agent's screenshots, through GLM-5.4's own image encoder.
- **Each picture is encoded once:** its embeddings are kept on SSD, found again by the picture's hash, and still there after a restart. When the
  space is full, the least recently used go first. Encoding a 1,200 x 1,000 screenshot (1,548 tokens) takes about 1.5 s.
- The encoder uses memory only while pictures arrive: it starts with the first one and ends after 5 minutes without any.

### Speed
- **Up to six drafted tokens a step,** from the model's own draft layer. Only drafts that are likely to hold are checked, and the main model
  decides every token, so the text is the same as without drafts.
- **Drafts from the conversation itself:** when text repeats, as in code edits, the tokens that followed last time are the drafts.
- **Weights load while the network is busy:** the next weights are brought into the GPU's L2 cache while the Sparks exchange data.
- **Balanced network paths:** both PCIe paths of each Spark's network chip carry the same load.
- **Prompts are processed 4,096 tokens at a time,** at about twice the PP of our vLLM recipe.

### Server
- OpenAI-compatible `/v1/chat/completions` with streaming, reasoning and tool calls.
- Up to 16 conversations are written in the same step.
- A request whose client disconnects is cancelled, also while its prompt is still being read.
- Starts in about 25 s.

## Limits
- Images only, no video or sound; a picture is scaled down to at most 4,096 tokens (about 1,790 x 1,790 pixels). Links to pictures are not fetched, for safety.
- Exactly four Sparks in a ring, and nothing else large running on them.
- At most 16 conversations are written in one step; more take turns.
- Prompts are read one after another, so a short question waits while a long prompt is being read.
- Conversations are kept over `glm54.sh stop`, not over a crash or power cut, and not when the engine is updated. Then they are read again.

## Use it
[docs/SETUP.md](docs/SETUP.md) has every step, from cabling to the first request. In short:
```
tools/install.sh                 # build, and copy to the four Sparks
~/glm54-run/glm54.sh start       # serve on port 8000
```

[docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) explains how the engine was built and checked.
To change the code, start with [AGENTS.md](AGENTS.md).

## Test it
- `tools/test.sh`: every test that needs no Spark; `--gpu` adds the kernels' tests on an RTX PRO 6000.
- [`bench/`](bench/README.md): the standard test of a running server: basic use, pictures and tools, PP and Gen for one and for many
  users, drafts, the KV cache, and quality in maths, knowledge, code and discussions. `compare.py` shows what differs between two versions.

## Licence
MIT ([LICENSE](LICENSE)); third-party material is listed in [NOTICE](NOTICE). The model has its own licence, and no weights are included here.
