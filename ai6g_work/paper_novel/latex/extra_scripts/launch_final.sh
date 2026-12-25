#!/bin/bash
cd /workspace/shaifali/ai6g_work/extra
# tuned configs (selected on tuning seeds 1,2 in cell 1_0.0): DQN lr=1e-4 gamma=0 ; PPO lr=1e-3 ent=0.01
for cell_obs in "1_0.0 reactive" "inf_0.0 reactive" "1_0.9 reactive" "1_0.9 blind" "regime95 reactive" "real_0.0 reactive"; do
  set -- $cell_obs
  for s in 42 43 44 45 46 47 48 49; do
    nohup python3 -I job2.py final $1 $2 DQN $s 0.0001 0.0 > /dev/null 2>&1 &
    nohup python3 -I job2.py final $1 $2 PPO $s 0.001 0.01 > /dev/null 2>&1 &
  done
done
# default configs for the new regime cell (8 seeds) and extra real-trace seeds (45-49; 42-44 exist)
for s in 42 43 44 45 46 47 48 49; do
  nohup python3 -I job2.py final regime95 reactive DQN $s 0.001 0.95 > /dev/null 2>&1 &
  nohup python3 -I job2.py final regime95 reactive PPO $s 0.0003 0.01 > /dev/null 2>&1 &
done
for s in 45 46 47 48 49; do
  nohup python3 -I job2.py final real_0.0 reactive DQN $s 0.001 0.95 > /dev/null 2>&1 &
  nohup python3 -I job2.py final real_0.0 reactive PPO $s 0.0003 0.01 > /dev/null 2>&1 &
done
wait
