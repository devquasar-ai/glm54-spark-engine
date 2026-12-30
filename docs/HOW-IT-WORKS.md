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
   (`engine/server/lookup.h`): copying code runs at 39-50 tok/s.
8. **Prompt processing** (`engine/model/prefill.cu`), 4,096 tokens at a time. For a large chunk the Sparks gather one pass's whole cache for the
   moment they need it; for a small chunk deep into a conversation they exchange the queries instead.
9. **Server** (`engine/server`, `frontend/`): several conversations share the decode steps, and a follow-up reuses its
   conversation's cache. Idle conversations move to SSD when memory runs short and come back in about a second. The chat template is ported to Rust and compared with the original on 3,107 conversations: the same
   tokens in all of them. 3,000 parsing cases for reasoning and tool calls also match.

10. **Images**, described below.

## Context limit and cache size
These are two numbers. The context limit, 524,288 tokens (`MAX_CTX`), is the longest one conversation can get, prompt and answer together.
The cache in memory is shared by all conversations and is sized at the start from the free memory: on our Sparks 570 pages of 1,024 tokens,
583,680 tokens, 5.88 GiB on each Spark. One conversation of full length fits, with about 59,000 tokens left for others. When the cache is
full, idle conversations move to SSD and come back when they continue.

A conversation lies in one unbroken run of pages. When it needs more and there is no free page behind it, the conversations around it are moved
aside in memory (some 20 ms) and it grows where it is, so one conversation may fill the whole cache (`engine/server/pool.h`).

A request that shares all but the last 1,024 tokens or fewer of an idle conversation continues it in place, instead of copying it. Agents send such series, for example a
permission check before each command; copies of them would fill the cache and then be written to SSD for nothing.

A planned stop keeps them all: the engine writes the conversations still in memory to SSD, every Spark saves a hash of each page, and the front end saves the
conversations' text, by which a follow-up is matched. The next start takes them back only if all four Sparks hold files of the same stop, build and weights, and
each page's hash is checked when it is read.

## Images
A picture goes through GLM-5.4's own image encoder (24 layers, 1.3 GB), which turns every 28 x 28 pixels into one row of 6,144 numbers. In
the language model such a row takes the place of a token's embedding.
- **The encoder** (`tools/vision/encoder.py`) is a small PyTorch process in a container without network on the first worker, reached over a
  pipe. The front end starts it for the first picture (about 3 s) and ends it after 5 minutes without one. It computes in 32-bit from the
  16-bit weights: in 16-bit, the rows of a detailed screenshot come out 18 % off, in 32-bit 0.003 %.
- **The front end** (`frontend/src/vision.rs`) keeps the encoded rows in a file on rank 0 named by the picture's hash, so the same
  picture is encoded once however often an agent sends it again. In the prompt's text the picture is a short marker with that hash. Follow-ups
  are found by comparing text, so they work with pictures as they do without.
- **The engine** (`engine/server/image.h`) gives a picture's rows ids of their own, made from the hash. Reuse of the cache, forks and the SSD tier
  compare those like any other token.
- **Positions.** GLM-5.4 gives every token three positions (time, height, width). They are equal for text; a picture's rows get their place in the
  grid. The text after a picture continues from its longer side, not from its number of rows, so from there on a token's position for the
  rotation differs from its place in the cache. The kernels take the two separately (`rr` and `pos` in `engine/attn`).
- **The rows enter on rank 0** through the exchange that already gathers the embeddings from the four Sparks, so nothing extra is sent.
- **Links are not fetched.** The server never downloads anything for a request: an address chosen by a client could point into the local
  network. A link is replaced with a note that tells the model the picture is not available. Pictures come inside the request (base64).

| Step | Where |
|---|---|
| Request, known pictures, encoded rows (files, about 19 MB for a 1,200 x 1,000 screenshot) | rank 0 |
| Encoder (PyTorch), only for a picture not seen before | first worker |
| Language model, over text and picture rows; its cache | all four Sparks |

Once a picture has been read, the cache holds what the model needs from it. Its rows are read again only if that part of the prompt is.

MiaAI-Lab's engine (v1.9.1) also has a separate PyTorch encoder and puts its rows in place of token embeddings. What differs:

| | MiaAI-Lab, DeepSeek-V4.1 | this engine, GLM-5.4 |
|---|---|---|
| Encoder runs | beside the front end, loaded all the time by default | on the first worker, only while pictures arrive |
| Encoder arithmetic | 16-bit | 32-bit |
| Encoded rows kept | in memory, 1 GB by default | in files on rank 0, 10 GiB by default, kept across restarts |
| A picture's layout | tokens that end each line | height and width positions |
| Same picture in the cache | picture hashes compared beside the tokens | the hash is part of the row ids |
| Video, links | yes; links to public addresses only | no |

Checks: the encoder against transformers' and against a 64-bit run; pictures with known answers (shapes, a table of 32 numbers, an
order form, a column of digits, two pictures in order); a table in the middle of a 10,000-token prompt; a 3,000 x 2,400 picture; the same answer after a
conversation with a picture went to SSD and back. Text answers are the same, letter for letter, as before images were added.

## Control words in text
The chat template separates messages with control tokens such as `<|user|>` and `</tool_call>`. Someone who works on a parser or a chat template writes the same words as
ordinary text. The original pipeline reads them as control tokens wherever they stand, which cuts answers short and lets a file's content pass for a new message.
Here only the template and the model can set a control token. In people's text, files and tool results the words are read as letters, and letters in an answer
never end a tool call (`frontend/src/plain.rs`). Nothing to configure. `/nothink` keeps its meaning.

## Checks against the original
The next token was compared with a PyTorch reference (32-bit, computed from the same checkpoint) on 2,304 positions of a well-known text:

| | same next token | KL divergence |
|---|---|---|
| decode path, 16-bit cache (single-GPU test) | 2,303 | 0.0002 |
| decode path, 4-bit cache | 2,300 | 0.0014 |
| prompt path, 4-bit cache | 2,298 | 0.0021 |

Through the API: 49 of the first 50 GSM8K problems right (low reasoning effort), and three words hidden in a 212,712-token prompt all found.

## Where the time goes
PP of 8,192 tokens, by kernel: experts 26 %, attention 24 %, exchanges between the Sparks after each half-layer 27 %.
A token without drafts takes 46-48 ms. Reading the weights alone would take about 35 ms at the Spark's memory speed.

## Where a step's time goes, and what hides it

One pass through an ordinary layer takes about 404 us with one row. About 190 us is reading the picked experts, at the memory's full speed.
About 110 us is the five exchanges on the ring. The rest is the other weights, the attention and the hand-over from kernel to kernel.

- **Weights are loaded while the network is busy.** During an exchange the GPU has nothing to compute, so a small kernel on a second stream
  brings the next weights into the L2 cache (`engine/model/l2pf.cu`, budgets in `Model::Windows`). The longest window runs from the attention
  heads' all-gather to the end of the all-to-all and fetches `W_UV` and most of `o_proj`, which then takes 25 us instead of 45.
- **Both PCIe paths of the network chip carry the same load.** What a neighbour has to pass on leaves on a different path for each neighbour, and so
  do the relays (`Options::cross` in `engine/comm/ring.h`). An all-reduce of 24 KB takes 16.5 instead of 17.2 us, one of 1 MB 165 instead of 202 us.
- **Drafts are cheap, checking them is not.** A draft pass takes about 1.3 ms: it reads a 4-bit copy of the output head, made at start (134 MB a
  Spark). Checking a draft takes about 15 ms, since every row brings experts of its own to read. So the engine drafts up to six tokens and checks
  only those that are likely to hold, judged by how far a draft's score leads the runner-up's (`engine/model/spec.h`). The full output head
  still decides every token, so the text is the same as without drafts.

Drafts that hold, by that lead (373 steps of prose and code, greedy):

| Lead | below 0.5 | 1 to 1.5 | 2 to 3 | 4 to 6 | above 6 |
|---|---|---|---|---|---|
| First draft | 27 % | 61 % | 78 % | 93 % | 99 % |
| Later drafts | 22 % | 29 % | 57 % | 85 % | 96 % |
