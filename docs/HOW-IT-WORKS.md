# How it works

GLM-5.4 has 78 layers, but layers 26-53 run twice, so a token goes through 106 layer passes. Each pass keeps its own cache.
This engine starts from the GLM-5.3-family engine in
[MiaAI-Lab's repository](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) and changes what GLM-5.4 needs. The
base's own notes are in `docs/upstream/`; where they differ from this page, this page is right.

## What was built, in order
1. **256 experts in NVFP4.** The base's expert kernels, tested again at this size.
2. **NVFP4 projections** (`engine/attn`): the 4-bit matrix products for the attention projections.
3. **A cache split over the Sparks** (`engine/attn/shard_attn.*`). Position p lives only on Spark p mod 4, in NVFP4: 352 bytes an
   entry, 10.8 KB a token on each Spark for all 106 passes. Each Spark computes all 64 heads over its own quarter of the keys; the
   partial results go to the Spark that owns the head and are merged there. The result is the same as with a full copy, up to
   rounding.
4. **The sparse-attention search, split the same way.** Each Spark proposes its best 2,048 keys, and the four lists are merged into
   the exact top 2,048.
5. **Weights** (`engine/weights/glm54.py`): the checkpoint cut into four files of 107 GB, with the bytes only rearranged.
   `verify54.py` compares them with the checkpoint.
6. **The loop** (`engine/model/model.cu`): the gate between the two cycles, and the second cycle's attention over the first
   cycle's chosen keys plus its own last 128 positions.
7. **Drafts** (`engine/model/mtp.cu`): the model's extra layer proposes two tokens a step, and the main model checks them. The text is the
   same as without drafts. When the last tokens stood earlier in the conversation, the tokens after them are used as drafts instead
   (`engine/server/lookup.h`): copying code runs at about 40 tok/s.
8. **Prompt processing** (`engine/model/prefill.cu`), 4,096 tokens at a time. For a large chunk the Sparks gather one pass's whole cache for the
   moment they need it; for a small chunk deep into a conversation they exchange the queries instead.
9. **Server** (`engine/server`, `frontend/`): several conversations share the decode steps, and a follow-up reuses its
   conversation's cache. Idle conversations move to SSD when memory runs short and come back in about a second. The chat template is ported to Rust and compared with the original on 3,107 conversations: the same
   tokens in all of them. 3,000 parsing cases for reasoning and tool calls also match.

## Checks against the original
The next token was compared with a PyTorch reference (32-bit, computed from the same checkpoint) on 2,304 positions of a well-known text:

| | same next token | KL divergence |
|---|---|---|
| decode path, 16-bit cache (single-GPU test) | 2,303 | 0.0002 |
| decode path, 4-bit cache | 2,300 | 0.0014 |
| prompt path, 4-bit cache | 2,298 | 0.0021 |

Through the API: 49 of the first 50 GSM8K problems right (low reasoning effort), and three words hidden in a 212,712-token prompt all found.

## Where the time goes
Reading 8,192 tokens, by kernel: experts 26 %, attention 24 %, exchanges between the Sparks after each half-layer 27 %.
A token without drafts takes 48 ms. Reading the weights alone would take about 35 ms at the Spark's memory speed.
