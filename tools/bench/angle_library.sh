#!/bin/bash
# Runs the whole angle + sound library test (tools/bench/angle_library.py), about 4-5 h on 4 cores.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
S="$PY -u tools/bench/angle_library.py"
OUT=data/bench/angle_library.json
for P in A B; do $S setup $P 0,0; done
for P in A B; do for ARM in none straight; do $S read $OUT $P 45,0 $ARM; done; done
for P in A B; do $S setup $P 45,0; $S read $OUT $P 45,0 same; done
for P in A B; do $S setup $P 45,0 --no-turn-back; $S read $OUT $P 45,0 same_raw; done
for ANG in 30,0 0,20 0,-20; do
  for P in A B; do
    $S setup $P $ANG
    for ARM in none straight same; do $S read $OUT $P $ANG $ARM; done
  done
done
for P in A B; do for ARM in none straight; do $S read $OUT $P 0,0 $ARM; done; done
$S summary $OUT
echo ALL DONE
