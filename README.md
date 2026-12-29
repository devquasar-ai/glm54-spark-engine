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
| One user, with drafts | 24-27 tok/s for stories, 30-36 for explanations and code, 39-50 when copying text | 21.5 tok/s |
| One user, without drafts | 21 tok/s | 12.3 tok/s |
| Reading a prompt of about 4,000 tokens | about 660 tok/s | about 330 tok/s |
| Reading a prompt of about 505,000 tokens | 525 tok/s (16 min) | not possible (262,144 at most) |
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
- Chat with reasoning, tool calls and streaming at `/v1/chat/completions`.
- Conversations of up to 524,288 tokens: five words hidden in a 505,000-token prompt were all found. All conversations share a cache
  of about 600,000 tokens in memory; idle ones move to SSD (64 GiB a Spark, about 6 million tokens) and come back in about a second.
- Images, in messages and in tool results (an agent's screenshots). A 1,200 x 1,000 screenshot is 1,548 tokens and takes about 1.5 s to
  encode, once; after that it is part of the conversation's cache like text.
- A follow-up question reuses the cache: over a 212,000-token conversation the first token came after 0.2 s.

## Limits
- Images only, no video or sound; a picture is scaled down to at most 4,096 tokens (about 1,790 x 1,790 pixels). Links to pictures are not fetched, for safety.
- Exactly four Sparks in a ring, and nothing else large running on them.
- At most 16 conversations are written in one step; more take turns.

## Use it
[docs/SETUP.md](docs/SETUP.md) has every step, from cabling to the first request. In short:
```
tools/install.sh                 # build, and copy to the four Sparks
~/glm54-run/glm54.sh start       # serve on port 8000
```

[docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) explains how the engine was built and checked.

## Licence
MIT ([LICENSE](LICENSE)); third-party material is listed in [NOTICE](NOTICE). The model has its own licence, and no weights are included here.
