#!/bin/bash
cd "$(dirname "$0")"
while read c a s; do python3 -I curve_job.py $c $a $s > curves16/$c.$a.$s.log 2>&1 & done <<L
real_0.0 DQN 46
real_0.0 DQN 55
real_0.0 DQN 56
1_0.0 DQN 50
1_0.0 DQN 55
inf_0.0 DQN 45
inf_0.0 DQN 47
inf_0.0 DQN 48
inf_0.0 DQN 49
inf_0.0 DQN 50
inf_0.0 DQN 51
inf_0.0 DQN 52
inf_0.0 DQN 54
inf_0.0 DQN 56
L
wait
echo done > curves16/done.flag
