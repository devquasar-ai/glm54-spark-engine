#!/bin/bash
# On rank 0's Spark: one ring54 run on the four Sparks (~/glm54-run on each: ring54, fleet.conf, weights/rank<r>.glw, tokens).
#   run54.sh SECONDS args...     every rank gets the same arguments; a rank that fails or the time limit ends all of them
# Stops only what it started (the pids in ~/glm54-run/r<rank>.pid).
set -u
mapfile -t W < <(sed -n 's/^RANK[1-3]_SSH=//p' ~/glm54-run/fleet.conf)
N=(local "${W[@]}")
LIM=$1; shift
A=$(printf '%q ' "$@")
on() { if [ $1 = 0 ]; then bash -c "$2" < /dev/null; else ssh -n -o BatchMode=yes -o ConnectTimeout=8 "${N[$1]}" "$2"; fi; }
stop() { for r in 0 1 2 3; do on $r 'cd ~/glm54-run; p=$(cat r'$r'.pid 2>/dev/null); [ -n "$p" ] && grep -qa "glm54-run\|ring54\|coll_tests" /proc/$p/cmdline 2>/dev/null && kill $p; rm -f r'$r'.pid' & done; wait; }
trap 'stop; exit 143' TERM INT HUP
for r in 0 1 2 3; do
  w=; [ $r = 0 ] && w=${WRAP0:-}   # WRAP0: a profiler around rank 0
  on $r "cd ~/glm54-run; echo 1000 > /proc/self/oom_score_adj; setsid nohup timeout $LIM $w ./${BIN:-ring54 --weights weights/rank%d.glw} --rank $r --fleet fleet.conf $A > r$r.log 2>&1 < /dev/null & echo \$! > ~/glm54-run/r$r.pid" &
done; wait
t0=$SECONDS
while sleep 1; do
  up=0
  for r in 0 1 2 3; do on $r 'p=$(cat ~/glm54-run/r'$r'.pid); kill -0 $p 2>/dev/null' && up=$((up + 1)); done
  [ $up = 0 ] && break
  if [ $up -lt 4 ]; then sleep 5; stop; break; fi
done
cat ~/glm54-run/r0.log
for r in 1 2 3; do echo "--- rank $r"; on $r "tail -n 3 ~/glm54-run/r$r.log"; done
echo "run54: $((SECONDS - t0)) s"
