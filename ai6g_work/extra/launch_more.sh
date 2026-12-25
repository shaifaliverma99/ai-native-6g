#!/bin/bash
# 8 additional training seeds (50-57); same configs as Table VII; evaluation seeds unchanged
cd /workspace/shaifali/ai6g_work/extra
for c in 1_0.0 inf_0.0 1_0.9 regime95 real_0.0; do
  for s in 50 51 52 53 54 55 56 57; do
    python3 -I job2.py final $c reactive DQN $s 0.0001 0.0 > /dev/null 2>&1 &
    python3 -I job2.py final $c reactive PPO $s 0.001 0.01 > /dev/null 2>&1 &
    python3 -I job2.py final $c reactive DQN $s 0.001 0.95 > /dev/null 2>&1 &
  done
done
wait
echo done > more_done.flag
