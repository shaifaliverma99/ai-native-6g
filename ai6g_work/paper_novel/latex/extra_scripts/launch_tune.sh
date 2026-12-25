#!/bin/bash
cd /workspace/shaifali/ai6g_work/extra
for s in 1 2; do
 for lr in 0.001 0.0003 0.0001; do for g in 0.0 0.5 0.95; do nohup python3 -I job2.py tune 1_0.0 reactive DQN $s $lr $g > logs2/t_dqn_${s}_${lr}_${g}.log 2>&1 & done; done
 for lr in 0.0003 0.001 0.0001; do for en in 0.01 0.05 0.001; do nohup python3 -I job2.py tune 1_0.0 reactive PPO $s $lr $en > logs2/t_ppo_${s}_${lr}_${en}.log 2>&1 & done; done
done
wait
