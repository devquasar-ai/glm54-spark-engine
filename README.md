# GLM-5.4 engine for four DGX Sparks

A C++/CUDA inference engine that runs [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) on four DGX Sparks connected in a ring, with an
OpenAI-compatible API. It uses the 4-bit weights of
[DevQuasar/zai-org.GLM-5.4-NVFP4](https://huggingface.co/DevQuasar/zai-org.GLM-5.4-NVFP4).

It is built on the engines published in
**[MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks)**, which gave us
the idea and most of the foundation: the ring communication, the expert kernels, the server and the front end. That work goes back to
[Andy Shu's dsgx10](https://github.com/blaesus/dsgx10) and [Patrick Moorhead's pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4). See
[CREDITS.md](CREDITS.md) for everyone involved.

## Speed

Measured on the same four Sparks as our [vLLM recipe](https://github.com/devquasar-ai/spark-vllm-recipes):

| | This engine | vLLM recipe |
|---|---:|---:|
| One user, with drafts | 26-27 tok/s | 21.5 tok/s |
| One user, without drafts | 20 tok/s | 12.3 tok/s |
| Reading a prompt of about 4,000 tokens | 590 tok/s | about 330 tok/s |
| Reading a prompt of about 212,000 tokens | 523 tok/s (6 min 39 s) | about 330 tok/s (257,000 tokens) |
| Longest conversation | 262,144 tokens | 262,144 tokens |
| Start | about 25 s | about 6 min |

Several users at once, short prompts, 200 tokens each. The vLLM figures come from another set of prompts, so compare them roughly:

| Users | Each | Together | vLLM together |
|---:|---:|---:|---:|
| 1 | 26.7 tok/s | 26.3 tok/s | 12.8 tok/s |
| 2 | 17.4 | 33.8 | 19.2 |
| 4 | 10.0 | 38.2 | 25.8 |
| 8 | 6.0 | 46.7 | 36.6 |
| 16 | 3.3 | 52.0 | 47.1 |
| 32 | 1.7 | 52.3 | 62.2 |

With about 30 users or more, vLLM produces more in total.

## What it does
- Chat with reasoning, tool calls and streaming at `/v1/chat/completions`.
- Conversations of up to 262,144 tokens. All conversations share a cache of about 418,000 tokens.
- A follow-up question reuses the cache: over a 212,000-token conversation the first token came after 0.2 s.

## Limits
- **Text only.** The model can read images, but this engine cannot yet; it refuses them. The vLLM recipes include one with vision.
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
