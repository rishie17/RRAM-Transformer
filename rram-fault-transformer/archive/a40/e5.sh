#!/bin/bash
# E5 fine-tunes. Usage: e5.sh GPU "tag:flags" ...
cd ~/memrooster
gpu=$1; shift
for job in "$@"; do
  tag=${job%%:*}; flags=${job#*:}; seed=${tag##*_}
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/finetune_rram.py --data data_generated/rram_finetune_v2.pkl \
    --epochs 40 --patience 10 --seed $seed --checkpoint-dir checkpoints/$tag $flags > logs/$tag.log 2>&1
  echo "$tag exit $? $(date -u +%FT%TZ)" >> logs/e5_done.log
done
