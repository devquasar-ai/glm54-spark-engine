#!/bin/bash
# On rank 0's Spark, from this repository: builds the engine and the front end and copies what a Spark needs to
# ~/glm54-run on all four. ~/glm54-run/fleet.conf must exist here (from fleet/example.conf).
#   tools/install.sh [target ...]     default: glm54_rank ring54 and the front end; a target alone builds only that one
set -eu
cd "$(dirname "$0")/.."; D=$HOME/glm54-run
[ -f "$D/fleet.conf" ] || { echo "write $D/fleet.conf first (see fleet/example.conf)"; exit 1; }
mapfile -t W < <(sed -n 's/^RANK[1-3]_SSH=//p' "$D/fleet.conf")
[ ${#W[@]} = 3 ] || { echo "$D/fleet.conf names ${#W[@]} workers, not 3"; exit 1; }
T=("$@"); [ $# -gt 0 ] || T=(glm54_rank ring54 glm54front)
cmake -S engine -B build > /dev/null
for h in "${W[@]}"; do ssh -n -o BatchMode=yes "$h" 'mkdir -p ~/glm54-run/weights'; done
for t in "${T[@]}"; do
  if [ "$t" = glm54front ]; then
    (cd frontend && PATH=$HOME/.cargo/bin:$PATH nice cargo build --release -j 8 2>&1 | tail -1)
    install frontend/target/release/glm54front "$D/"; continue
  fi
  nice cmake --build build --target "$t" -j 12 | tail -1
  f=$(find build -name "$t" -type f -perm -u+x | head -1); install "$f" "$D/$t"
  p=(); for h in "${W[@]}"; do scp -q "$f" "$h:glm54-run/$t.new" && ssh -n "$h" "mv glm54-run/$t.new glm54-run/$t" & p+=($!); done
  for i in "${p[@]}"; do wait "$i"; done
done
for h in "${W[@]}"; do scp -q "$D/fleet.conf" "$h:glm54-run/"; done
# the image encoder, on the first worker (its weights: docs/SETUP.md, "Images")
ssh -n "${W[0]}" 'mkdir -p ~/glm54-run/vision' && scp -q tools/vision/encoder.py "${W[0]}:glm54-run/vision/"
install tools/glm54.sh tools/run54.sh "$D/"; echo "installed on the four Sparks"
