#!/bin/bash
cd /workspace/shaifali/ai6g_work/extra
for cell in real_0.0 inf_0.0 regime95; do for s in 1 2; do
 for lr in 0.001 0.0003 0.0001; do for g in 0.0 0.5 0.95; do python3 -I job2.py tune $cell reactive DQN $s $lr $g > logs2/tc_dqn_${cell}_${s}_${lr}_${g}.log 2>&1 & done; done
 for lr in 0.001 0.0003 0.0001; do for en in 0.01 0.05 0.001; do python3 -I job2.py tune $cell reactive PPO $s $lr $en > logs2/tc_ppo_${cell}_${s}_${lr}_${en}.log 2>&1 & done; done
done; done
wait
echo done > logs2/tune_cells_done
