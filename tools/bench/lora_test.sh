#!/bin/bash
# LoRA setup tuning test (tools/bench/lora_test.py); waits for the daily-learning test to end.
cd "$(dirname "$0")/../.."
while pgrep -f daily_learn.sh >/dev/null; do sleep 60; done
S=".venv/bin/python -u tools/bench/lora_test.py"
for R in 8 32; do $S tune A $R && $S read A $R; done
echo LORA DONE
