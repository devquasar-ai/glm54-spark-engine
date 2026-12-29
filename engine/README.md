# The engine

C++20 and CUDA for the DGX Spark's GPU (GB10, `sm_121a`). It also builds for an RTX PRO 6000 (`-DGPU_ARCH=120`), which is enough for
the kernel tests. Every folder with a `CMakeLists.txt` is a part:

| Folder | What it does |
|---|---|
| `common/` | error checks |
| `weights/` | the weight files: the converter (`glm54.py`), the format (`glw.h`), the loader |
| `comm/` | exchanges between the four Sparks (RDMA started from the GPU), the fleet file |
| `attn/` | attention: projections, key search, the split cache, norms, the head |
| `experts/` | picking and running the experts |
| `model/` | the forward pass from these parts: decode steps, prompt processing, sampling, drafts |
| `server/` | the program `glm54_rank`: sessions, scheduling, the cache pool and its SSD tier |

Start reading at `model/model.h` (what a step is and what must hold) and `server/cmd.h` (how the four ranks stay in step).

Build: `cmake -S engine -B build && cmake --build build -j4`. Tests that need no Spark: `tools/test.sh`.

The engine comes from engines for other models. Comments call them "the FP8 base engine" (GLM-5.3), "the INT4 base model" (a GLM-5.3 with
168 experts) and "the upstream DeepSeek engine"; their formats INT4, FP8 and BF16 experts are still in the kernels and their tests, but
GLM-5.4 uses NVFP4 everywhere except in the few BF16 parts listed in `model/bind.cu`. `docs/upstream/` holds their documents.
