#!/bin/bash
# 13 new seeds (45-57) x 2 algos x 3 cells with history saved; seeds 42-44 already in results/mux_drl_curves_*.csv
cd "$(dirname "$0")"
for c in real_0.0 1_0.0 inf_0.0; do for a in DQN PPO; do for s in $(seq 45 57); do
  python3 -I curve_job.py $c $a $s > curves16/$c.$a.$s.log 2>&1 &
done; done; done
wait
echo done > curves16/done.flag
