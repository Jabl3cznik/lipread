#!/bin/bash
# Self-training test (tools/bench/daily_learn.py), about 1.5 h on 4 cores.
cd "$(dirname "$0")/../.."
S=".venv/bin/python -u tools/bench/daily_learn.py"
$S label
for ARM in conf true all; do $S tune $ARM && $S read $ARM; done
echo DAILY DONE
