#!/bin/bash
# every step in order; finished steps are skipped
[ -f env.sh ] && source env.sh; PY=${PY:-$HOME/miniconda3/envs/dl/bin/python}; set -o pipefail
for s in 01_attention_by_hand 02_train_unet 03_train_transformer 04_measure 05_show_gaps 06_finetune_other_scanner 07_train_generator 08_sharp_or_right 09_check_the_checks 10_train_hybrid 11_train_hybrid_generator 12_measure_hybrid; do
  echo "== $s $(date +%H:%M)"; $PY $s.py 2>&1 | tee results/$s.log | tail -3 || { echo "$s failed"; exit 1; }
done
