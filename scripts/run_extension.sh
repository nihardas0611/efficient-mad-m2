#!/bin/bash
# [EXT] Experiments for the hybrid-masking + early-stopping extension.
# Usage (from repo root): bash scripts/run_extension.sh qwen2.5-7b gsm8k 0
# Hybrid tau values: by default picked once from the first seed's plain-MAD run (25th/50th/75th
# percentile of the top-2 confidence gap, see pick_tau.py) and reused for every seed.
# Set TAUS="0.01 0.03 0.05" to fix them by hand.
MODEL=${1:-qwen2.5-7b}; DATASET=${2:-gsm8k}; GPU=${3:-0}
SEEDS=${SEEDS:-"41 42 43"}; N=${N:-100}; SAVE=${SAVE:-results}; EXTRA=${EXTRA:-}  # EXTRA="--parallel" for 2-GPU models
TAUS=${TAUS:-}
OUT=$SAVE/ext/$MODEL/$DATASET
# CUDA_VISIBLE_DEVICES is set before Python starts, so two jobs running at once stay on their own GPU.
run() { CUDA_VISIBLE_DEVICES=$GPU python multi_agent_debate.py --model_name $MODEL --dataset $DATASET --gpu_id $GPU \
          --num_agents 3 --max_round 2 --num_samples $N --save_path $SAVE --exp_name ext $EXTRA "$@"; }
for s in $SEEDS; do
  run --seed $s --prune_strategy naive
  if [ -z "$TAUS" ]; then
    TAUS=$(python pick_tau.py $OUT/mad_3agents_2rounds_seed$s.json) || { echo ">>>>>> pick_tau failed; using 0.01 0.03 0.05"; TAUS="0.01 0.03 0.05"; }
    mkdir -p $OUT && echo "$TAUS" > $OUT/taus.txt
    echo ">>>>>> hybrid tau values for $DATASET: $TAUS (same for every seed)"
  fi
  MID=$(echo $TAUS | awk '{print $(int((NF+1)/2))}')
  run --seed $s --prune_strategy objective
  run --seed $s --prune_strategy subjective
  for tau in $TAUS; do run --seed $s --prune_strategy hybrid --gate_tau $tau; done
  run --seed $s --prune_strategy hybrid --gate_tau $MID --early_stop
  run --seed $s --prune_strategy naive --early_stop
done
