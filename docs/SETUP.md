# Setup, step by step

You need four DGX Sparks (or other GB10 machines) cabled as a ring with their ConnectX-7 ports: each one's port f0 to the
next one's port f1. No switch is needed. Rank 0 must reach the other three with `ssh` without a password.

## 1. Fleet file
On rank 0's Spark:
```
mkdir -p ~/glm54-run && cp fleet/example.conf ~/glm54-run/fleet.conf
```
Fill in the hostnames, the SSH addresses of ranks 1-3 and the addresses of the ring ports (`ip -br addr`, `ibdev2netdev`).

## 2. Weights
Download [DevQuasar/zai-org.GLM-5.4-NVFP4](https://huggingface.co/DevQuasar/zai-org.GLM-5.4-NVFP4) (442 GB) and cut it into one
file for each Spark. This needs Python with numpy, no GPU, and 400 GB of disk; it took 4.5 minutes with 20 jobs on a workstation.
```
python3 engine/weights/glm54.py --ckpt GLM-5.4-NVFP4 --out glw --jobs 20
python3 engine/weights/verify54.py --help      # compares the files with the checkpoint
```
Copy `glw/rank<r>.glw` (107 GB) to `~/glm54-run/weights/` on the Spark of rank r. Copy `tokenizer.json` from the checkpoint to
`~/glm54-run/` on rank 0. The weights are not requantised: the NVFP4 values are only rearranged.

## 3. Build and install
On rank 0's Spark, with CUDA 13, CMake 3.28 or newer and Rust (`rustup`):
```
tools/install.sh
```
It builds the engine and the front end and copies them to `~/glm54-run` on all four.

## 4. Run
Stop anything else that uses the Sparks' memory: the engine needs 110 GiB available on each.
```
~/glm54-run/glm54.sh start       # 107 GB a Spark; about 25 s
~/glm54-run/glm54.sh status
~/glm54-run/glm54.sh stop
```
The API is at `http://<rank 0>:8000/v1`, model name `glm-5.4`:
```
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.4", "reasoning_effort": "low", "stream": true,
  "messages": [{"role": "user", "content": "Explain RDMA in 200 words."}]}'
```

| Setting (environment) | Default | |
|---|---|---|
| `PORT` | 8000 | |
| `ADDRS` | localhost and the default route's address | addresses to listen on |
| `KEY_FILE` | none | file with an API key; without it anyone on the network can use the API |
| `MAX_CTX` | 524288 | tokens one conversation may reach (less if a Spark has less memory free) |
| `DISK_GIB` | 64 | SSD space for idle conversations, this much on each of the four Sparks, in `~/glm54-run/spill`; 0: they are dropped |
| `KEEP_DAYS` | 7 | conversations are kept over a stop and start unless unused for this many days; 0: none is kept |
| `IMAGE_GIB` | 10 | SSD space for encoded pictures, on rank 0 only, in `~/glm54-run/images` |
| `ENGINE_ARGS` | | more options, listed at the top of `engine/server/main.cpp` |

Settings can stand in `~/glm54-run/settings` on rank 0, one `NAME=value` a line, so that they hold for every start; the environment goes first:
```
DISK_GIB=32
IMAGE_GIB=4
```
The cache on SSD is one file a Spark, reserved in full at the start. `glm54.sh stop` keeps it (with `KEEP_DAYS=0` it is removed) and first writes the conversations in memory to it. The
conversations' text is kept beside it on rank 0, readable only by you. After a crash, or with another build of the engine or other weights, the next start begins empty.
A smaller `DISK_GIB` cuts the file at the next start and drops the conversations that no longer fit. Each Spark holds a quarter of every
conversation, so all four use the same amount; one with less free space (32 GiB are always left free) lowers it for all. One GiB on each Spark
is room for about 99,000 tokens. `glm54.sh status` shows what is used on each Spark.

**Monitoring:** `GET /metrics` gives counters in Prometheus' text form: requests running and waiting, tokens read, taken from the cache and generated, and
times (first token, queue, prompt reading, answering). Like `/health` it needs no API key; it holds no conversation text.

`reasoning_effort` is `low`, `high` or `max` (the model's default); a request that names none and allows at most 8,192 tokens gets `low`. Logs: `serve.log`, `front.log` in `~/glm54-run`.

### Images
Optional. Without this step the model reads a note in place of a picture. The encoder runs on the first worker, in any Docker image for
arm64 with PyTorch, safetensors and Pillow (our vLLM image has them); it needs about 3 GB of memory while it works. On the machine with the checkpoint:
```
python3 tools/vision/encoder.py --extract GLM-5.4-NVFP4 vision.safetensors        # 1.3 GB
```
Copy the file to `~/glm54-run/vision/` on the first worker, readable for all (`chmod 644`). `tools/install.sh` puts the program beside it. Then:

| Setting (environment) | Default | |
|---|---|---|
| `VISION_IMAGE` | `vllm-glm54:latest` | the Docker image |
| `VISION_HOST` | the first worker | where the encoder runs |
| `MAX_IMAGE_TOKENS` | 4096 | larger pictures are scaled down to this many tokens |
| `IMAGES` | 1 | 0: off |

Encoded pictures are kept in `~/glm54-run/images` on rank 0, at most `IMAGE_GIB`, readable only by you. The least recently used go first; if the
pictures of the requests being answered fill the limit by themselves, a further one becomes a note.

## 5. Check
```
~/glm54-run/run54.sh 120 --max-ctx 262144 --drafts 2 bench 262000 1,4,16      # decode steps over a full cache
~/glm54-run/run54.sh 120 --max-ctx 262144 pp 0 512,4096,16384                 # prompt processing
```
Stop the server first. With the server running, `bench/run.py` is the standard test ([bench/README.md](../bench/README.md)). Front end: `cargo test --release` in `frontend/` (needs the checkpoint's `tokenizer.json` there).
