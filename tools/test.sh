#!/bin/bash
# Every test that needs no other Spark and no running server. Run it before each commit.
#   tools/test.sh              host tests: engine (ctest) and front end (cargo). Builds what they need.
#   tools/test.sh --gpu [DATA] also the GPU kernels, on this machine's first GPU (needs ~10 GB of its memory). DATA: a folder
#                              with ref-bf16 (engine/attn/tests/gen_ref.py) and nv0, nv30 (engine/attn/tests/dump_nvfp4.py);
#                              without it only the kernels tested on random numbers.
# BUILD: the build folder (build); ARCH: 121 on a Spark, 120 on an RTX PRO 6000. Exit status 0: everything passed.
# Not here, because they need the four Sparks: ring_test, coll_tests, ring54 (tools/run54.sh) and engine/server/tests/*_test.py.
set -u
cd "$(dirname "$0")/.."; B=${BUILD:-build}; GPU=0; DATA=
[ "${1:-}" = --gpu ] && { GPU=1; DATA=${2:-}; }
if [ -z "${ARCH:-}" ]; then ARCH=121; [ "$(uname -m)" = x86_64 ] && ARCH=120; fi
L=$(mktemp -d); trap 'rm -rf "$L"' EXIT; BAD=0
say() { if [ "$1" = 0 ]; then echo "PASS  $2"; else echo "FAIL  $2"; tail -n 25 "$3"; BAD=1; fi; }

T=(evict_test pool_test lookup_test image_test disk_test glw_rank_test)
[ $GPU = 1 ] && T+=(shard_tests test_experts attn_tests nvfp4_tests)
( cmake -S engine -B "$B" -DGPU_ARCH="$ARCH" && nice cmake --build "$B" -j 12 --target "${T[@]}" ) > "$L/build" 2>&1 &
b=$!
( cd frontend && PATH=$HOME/.cargo/bin:$PATH nice cargo test --release -j 8 ) > "$L/front" 2>&1 & f=$!
wait $b; r=$?; say $r "engine build" "$L/build"
if [ $r = 0 ]; then ctest --test-dir "$B" -j 8 --output-on-failure > "$L/host" 2>&1; say $? "engine, host tests" "$L/host"; fi
wait $f; say $? "front end" "$L/front"
if [ $GPU = 1 ] && [ $r = 0 ]; then  # one after another: they share the GPU
  gpu() { local n=$1; shift; "$@" > "$L/gpu" 2>&1; say $? "GPU: $n" "$L/gpu"; }
  gpu "attention over the split cache" "$B/attn/shard_tests"
  gpu "experts, NVFP4" "$B/experts/test_experts" --fmt q4 cpu deq route decode prefill
  if [ -n "$DATA" ]; then
    gpu "attention kernels against PyTorch" "$B/attn/attn_tests" "$DATA/ref-bf16"
    gpu "NVFP4 projections of real layers" "$B/attn/nvfp4_tests" "$DATA/nv0" "$DATA/nv30"
  fi
fi
exit $BAD
