#!/bin/bash
cd /workspace/shaifali/ai6g_work/extra; mkdir -p logs
for c in "1 0.0 reactive" "inf 0.0 reactive"; do for a in DQN PPO; do for s in 45 46 47 48 49; do set -- $c; nohup python3 -I job.py $1 $2 $3 $a $s > logs/$1_$2_$3_$a_$s.log 2>&1 & done; done; done
for o in reactive blind; do for a in DQN PPO; do for s in 42 43 44; do nohup python3 -I job.py 1 0.9 $o $a $s > logs/1_0.9_${o}_${a}_$s.log 2>&1 & done; done; done
wait
