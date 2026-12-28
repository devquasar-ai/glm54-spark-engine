#!/bin/bash
# GLM-5.4 on the four Sparks, run on rank 0's Spark: glm54.sh start | stop | status
#   an OpenAI-compatible server on port ${PORT:-8000}; logs and binaries in ~/glm54-run
# Settings: ADDRS (addresses to listen on), PORT, MAX_CTX (positions a session may reach), KEY_FILE (an API key file),
#   DISK_GIB (idle sessions move to SSD, this much on each Spark: 64; 0: they are dropped),
#   ENGINE_ARGS (more of glm54_rank's options). The workers and the addresses come from ~/glm54-run/fleet.conf.
set -u
D=$HOME/glm54-run; cd "$D" || exit 1
PORT=${PORT:-8000}; MAX_CTX=${MAX_CTX:-524288}; DISK_GIB=${DISK_GIB:-64}; SOCK=$D/engine.sock
ADDRS=${ADDRS:-127.0.0.1 $(ip -4 route get 1.1.1.1 | grep -oP 'src \K\S+')}
mapfile -t W < <(sed -n 's/^RANK[1-3]_SSH=//p' fleet.conf)
SSH=(ssh -n -o BatchMode=yes -o ConnectTimeout=10)
ARGS="--mode serve --fleet fleet.conf --weights $D/weights/rank%d.glw --max-ctx $MAX_CTX --disk-dir $D/spill --disk-gib $DISK_GIB
      --disk-rank0-gib $DISK_GIB --margin-gib 4 --worker-margin-gib 4 --min-free-gib 5 ${ENGINE_ARGS:-}"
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
    (echo 1000 > /proc/self/oom_score_adj; exec setsid nohup ./glm54_rank --rank 0 --socket "$SOCK" $ARGS) > serve.log 2>&1 < /dev/null &
    for i in $(seq 120); do [ -S "$SOCK" ] && break; sleep 1; running || break; done
    [ -S "$SOCK" ] || { echo "the engine did not start:"; tail -5 serve.log; "$0" stop; exit 1; }
    setsid nohup ./glm54front serve $(printf -- "--listen %s:$PORT " $ADDRS) --engine-socket "$SOCK" --tokenizer "$D/tokenizer.json" \
      ${KEY_FILE:+--api-key-file "$KEY_FILE"} --max-tokens 65536 --short-effort low > front.log 2>&1 < /dev/null &
    for i in $(seq 20); do up && break; sleep 0.5; done
    up && echo "serving: $(printf "http://%s:$PORT/v1 " $ADDRS)" || { echo "the front end did not start:"; tail -5 front.log; exit 1; } ;;
  stop)
    pkill -TERM -x glm54front; pkill -TERM -x glm54_rank   # rank 0 ends its requests and stops the others
    for i in $(seq 40); do running || break; sleep 0.5; done
    pkill -KILL -x glm54_rank
    for h in "${W[@]}"; do "${SSH[@]}" $h 'for i in $(seq 20); do pgrep -x glm54_rank > /dev/null || exit; sleep 0.5; done; pkill -KILL -x glm54_rank' & done; wait
    rm -f "$SOCK"; echo "GLM-5.4 stopped" ;;
  status)
    up && echo "serving on port $PORT" || { running && echo "starting or not answering" || echo "not running"; }
    grep -E "cache pool: a session" serve.log 2>/dev/null | cut -c1-260 ;;
  *) echo "usage: glm54.sh start | stop | status"; exit 2 ;;
esac
