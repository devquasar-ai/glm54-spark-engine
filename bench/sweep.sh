#!/bin/bash
# 2.3 Drafts (MTP): Gen speed without drafts and with up to K of them. THIS RESTARTS THE SERVER for every setting.
#   HEAD=spark-1 bench/sweep.sh LABEL ["no 1 2 3 4 6 8"]     (needs BENCH_URL and BENCH_LOG_CMD as run.py does)
# TABLE="no 1 2": the settings in the table, when some were run before. Every setting starts with an empty cache (KEEP_DAYS=0). Results: results/LABEL-kK.json; a table at the end. The text must be the same in every column: drafts may change the speed only.
set -u
cd "$(dirname "$0")"; L=$1; KS=${2:-no 1 2 3 4 6 8}; H=${HEAD:?the first Spark}
for k in $KS; do
  o="--spec-drafts $k"; [ "$k" = no ] && o=--no-spec
  ssh -n -o BatchMode=yes "$H" "~/glm54-run/glm54.sh stop > /dev/null; KEEP_DAYS=0 ENGINE_ARGS='$o' ~/glm54-run/glm54.sh start" | tail -1
  ./run.py "$L-k$k" --only 2.1 --level quick --note="$o" | grep -E "Gen,|FAIL"
done
ssh -n -o BatchMode=yes "$H" "~/glm54-run/glm54.sh stop > /dev/null; ~/glm54-run/glm54.sh start" | tail -1     # as usual again
python3 - "$L" ${TABLE:-$KS} <<'P'
import json, sys
L, KS = sys.argv[1], sys.argv[2:]
T = {k: {t["name"]: t for t in json.load(open(f"results/{L}-k{k}.json"))["tests"] if t["name"].startswith("Gen,")} for k in KS}
print("Gen, tok/s        " + "".join(f"{'none' if k == 'no' else k:>7s}" for k in KS) + "   text")
for n in T[KS[0]]:
    print(f"{n[5:]:18s}" + "".join(f"{T[k][n]['metrics']['Gen']:7.1f}" for k in KS) + ("   same" if len({T[k][n]["digest"] for k in KS}) == 1 else "   DIFFERS"))
P
