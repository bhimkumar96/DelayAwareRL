#!/bin/sh
# Reproduce the results of the paper. Finished runs are kept, so the script can be restarted.
# The trained policies are already stored in unknown_results; move a file out of that folder to train it again.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
L=unknown_results/logs; mkdir -p $L
python design.py > $L/certificates.txt 2>&1          # node matrices and constants of the certified layer
python pair_dual.py >> $L/certificates.txt 2>&1      # dual certificate for the number of stored modes
for m in SAC DDPG PPO; do for p in cstr bio; do for s in 1 2 3; do echo "$p $s $m"; done; done; done |
 xargs -P 9 -L 1 sh -c 'python -W ignore unknown_baselines.py $0 $1 $2 > unknown_results/logs/$0_$1_$2.txt 2>&1'
python -W ignore unknown_feedback.py > $L/proposed.txt 2>&1
python -W ignore unknown_study.py comparison learning heldout components > $L/study.txt 2>&1
python -W ignore unknown_figures.py main > $L/figures.txt 2>&1
echo finished
