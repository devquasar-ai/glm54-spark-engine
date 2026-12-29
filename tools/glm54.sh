#!/bin/bash
# GLM-5.4 on the four Sparks, run on rank 0's Spark: glm54.sh start | stop | status
#   an OpenAI-compatible server on port ${PORT:-8000}; logs and binaries in ~/glm54-run
# Settings: ADDRS (addresses to listen on), PORT, MAX_CTX (positions a session may reach), KEY_FILE (an API key file),
#   DISK_GIB (SSD space for idle sessions, this much on each of the four Sparks: 64; 0: they are dropped),
#   KEEP_DAYS (conversations unused for longer are not kept over a stop and start: 7; 0: none is kept; whole days),
#   IMAGE_GIB (SSD space for encoded images, on rank 0 only: 10; whole GiB),
#   IMAGES (1: take images, when the encoder is installed on a worker: docs/HOW-IT-WORKS.md, "Images"; 0: a note in their place),
#   VISION_HOST (that worker: the first), VISION_IMAGE (a Docker image with PyTorch and Pillow), MAX_IMAGE_TOKENS (4096),
#   ENGINE_ARGS (more of glm54_rank's options). The workers and the addresses come from ~/glm54-run/fleet.conf.
#   They can stand in ~/glm54-run/settings, a line NAME=value each; the environment goes first.
set -u
D=$HOME/glm54-run; cd "$D" || exit 1
while IFS='=' read -r k v; do  # read as text, not run
  case $k in ADDRS|PORT|MAX_CTX|KEY_FILE|DISK_GIB|KEEP_DAYS|IMAGE_GIB|IMAGES|VISION_HOST|VISION_IMAGE|MAX_IMAGE_TOKENS|ENGINE_ARGS)
    [ -n "${!k+x}" ] || printf -v "$k" %s "$v" ;;
  ''|\#*) ;; *) echo "settings: unknown: $k"; exit 2 ;; esac
done < <(cat settings 2> /dev/null)
PORT=${PORT:-8000}; MAX_CTX=${MAX_CTX:-524288}; DISK_GIB=${DISK_GIB:-64}; IMAGE_GIB=${IMAGE_GIB:-10}; KEEP_DAYS=${KEEP_DAYS:-7}; SOCK=$D/engine.sock
[[ $DISK_GIB =~ ^[0-9]+$ && $IMAGE_GIB =~ ^[1-9][0-9]*$ ]] || { echo "DISK_GIB and IMAGE_GIB: whole numbers of GiB (IMAGE_GIB at least 1; IMAGES=0 turns images off)"; exit 2; }
[[ $KEEP_DAYS =~ ^[0-9]+$ ]] || { echo "KEEP_DAYS: whole days (0: conversations are not kept over a stop)"; exit 2; }
ADDRS=${ADDRS:-127.0.0.1 $(ip -4 route get 1.1.1.1 | grep -oP 'src \K\S+')}
mapfile -t W < <(sed -n 's/^RANK[1-3]_SSH=//p' fleet.conf)
SSH=(ssh -n -o BatchMode=yes -o ConnectTimeout=10)
ARGS="--mode serve --fleet fleet.conf --weights $D/weights/rank%d.glw --max-ctx $MAX_CTX --disk-dir $D/spill --disk-gib $DISK_GIB
      --disk-rank0-gib $DISK_GIB --margin-gib 4 --worker-margin-gib 4 --min-free-gib 5 ${ENGINE_ARGS:-}"
TA=()  # conversations kept over a stop: the engine's caches, and the front end's table that finds them again
if [ "$DISK_GIB" -gt 0 ] && [ "$KEEP_DAYS" -gt 0 ]; then
  ARGS="$ARGS --keep-gib $DISK_GIB --keep-days $KEEP_DAYS"; TA=(--table-file "$D/spill/sessions.table" --table-days "$KEEP_DAYS")
fi
V=${VISION_HOST:-${W[0]}}; VISION_IMAGE=${VISION_IMAGE:-vllm-glm54:latest}; VA=()
vision() {  # the front end's options for images, in VA; none when the encoder is not there
  [ "${IMAGES:-1}" = 1 ] || return
  "${SSH[@]}" $V "[ -s ~/glm54-run/vision/vision.safetensors ] && [ -s ~/glm54-run/vision/encoder.py ] && docker image inspect $VISION_IMAGE" > /dev/null 2>&1 ||
    { echo "no image encoder on $V: images become a note"; return; }
  VA=(--image-dir "$D/images" --image-gib "$IMAGE_GIB" --vision-cmd "exec ssh -T -o BatchMode=yes -o ConnectTimeout=10 $V 'exec docker run --rm -i --gpus all --network none \
    --memory 3g -v ~/glm54-run/vision:/v:ro -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e MAX_IMAGE_TOKENS=${MAX_IMAGE_TOKENS:-4096} --entrypoint python3 $VISION_IMAGE -u /v/encoder.py /v/vision.safetensors'")
}
up() { curl -s -m 3 -o /dev/null "http://127.0.0.1:$PORT/health" -w '%{http_code}' | grep -q 200; }
running() { pgrep -x glm54_rank > /dev/null; }
case "${1:-}" in
  start)
    running && { up && echo "already serving" || echo "already starting"; exit 0; }
    ss -ltn | grep -qE "[:.]($PORT|8888) " && { echo "port $PORT or 8888 is in use: stop the other model first"; exit 1; }
    for h in local "${W[@]}"; do
      q='awk "/^MemAvailable/{printf \"%d\",\$2/1048576}" /proc/meminfo'
      if [ $h = local ]; then a=$(eval "$q"); else a=$("${SSH[@]}" $h "$q"); fi
      [ "${a:-0}" -ge 110 ] || { echo "$h has only ${a:-?} GiB of memory available, 110 needed: is another model running?"; exit 1; }
    done
    rm -f "$SOCK"; r=1
    for h in "${W[@]}"; do
      "${SSH[@]}" $h "cd $D && echo 1000 > /proc/self/oom_score_adj; setsid nohup ./glm54_rank --rank $r $(echo $ARGS) > serve.log 2>&1 < /dev/null &"
      r=$((r + 1))
    done
    (echo 1000 > /proc/self/oom_score_adj; exec setsid nohup ./glm54_rank --rank 0 --socket "$SOCK" --image-dir "$D/images" $ARGS) > serve.log 2>&1 < /dev/null &
    for i in $(seq 120); do [ -S "$SOCK" ] && break; sleep 1; running || break; done
    [ -S "$SOCK" ] || { echo "the engine did not start:"; tail -5 serve.log; "$0" stop; exit 1; }
    [ ${#TA[@]} -gt 0 ] || rm -f "$D/spill/sessions.table"
    vision
    setsid nohup ./glm54front serve $(printf -- "--listen %s:$PORT " $ADDRS) --engine-socket "$SOCK" --tokenizer "$D/tokenizer.json" \
      ${KEY_FILE:+--api-key-file "$KEY_FILE"} --max-tokens 65536 --short-effort low "${TA[@]}" "${VA[@]}" > front.log 2>&1 < /dev/null &
    for i in $(seq 20); do up && break; sleep 0.5; done
    up && echo "serving: $(printf "http://%s:$PORT/v1 " $ADDRS)" || { echo "the front end did not start:"; tail -5 front.log; exit 1; } ;;
  stop)
    pkill -TERM -x glm54front; pkill -TERM -x glm54_rank   # rank 0 ends its requests and stops the others
    # it finishes the chunk it reads, writes the conversations in memory to SSD, and the front end saves its table
    for i in $(seq 240); do running || pgrep -x glm54front > /dev/null || break; sleep 0.5; done
    pkill -KILL -x glm54_rank; pkill -KILL -x glm54front
    grep -h "^serve: kept sessions: .* for the next start" serve.log 2> /dev/null | tail -1
    for h in "${W[@]}"; do "${SSH[@]}" $h 'for i in $(seq 20); do pgrep -x glm54_rank > /dev/null || exit; sleep 0.5; done; pkill -KILL -x glm54_rank' & done; wait
    rm -f "$SOCK"; echo "GLM-5.4 stopped" ;;
  status)
    up && echo "serving on port $PORT" || { running && echo "starting or not answering" || echo "not running"; }
    grep -E "cache pool: a session" serve.log 2>/dev/null | cut -c1-260
    for h in local "${W[@]}"; do
      q='du -sBM ~/glm54-run/spill ~/glm54-run/images 2>/dev/null | awk "{n=split(\$2,a,\"/\"); printf \"%s %.1f GiB  \", a[n]==\"spill\"?\"idle sessions\":\"images\", \$1/1024}"; df -BG --output=avail ~ | tail -1 | tr -d " G" | sed "s/$/ GiB free/"'
      if [ $h = local ]; then printf 'SSD %-16s' "rank 0"; eval "$q"; else printf 'SSD %-16s' "$h"; "${SSH[@]}" $h "$q"; fi
    done
    echo "limits: DISK_GIB=$DISK_GIB on each Spark, IMAGE_GIB=$IMAGE_GIB on rank 0 (as set now; a change counts from the next start)" ;;
  *) echo "usage: glm54.sh start | stop | status"; exit 2 ;;
esac
