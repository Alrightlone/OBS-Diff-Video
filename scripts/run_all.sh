#!/bin/bash
# Full pipeline for every configuration in CONFIGS, in one go. Restartable: finished videos and
# finished eval jobs are skipped, so re-running only does what is missing.
#
#   CONFIGS="dense l1_s25 obs_s25 l1_s15 obs_s15" bash scripts/run_all.sh
set -eu
: "${CONFIGS:=dense l1_s25 obs_s25 l1_s15 obs_s15}"
: "${MODEL:=Wan-AI/Wan2.1-T2V-1.3B-Diffusers}"
: "${NGPU:=8}"
: "${INDICES:=0,1,2,3,4}"
: "${FULL_INFO:=third_party/VBench/vbench/VBench_full_info.json}"
DIMS_SC="subject_consistency,dynamic_degree,aesthetic_quality,imaging_quality"
DIMS_BC="background_consistency"

if [ ! -f runs/hessians/calib_meta.json ]; then
  echo "== calibration =="
  for r in $(seq 0 $((NGPU - 1))); do
    RANK=$r WORLD_SIZE=$NGPU CUDA_VISIBLE_DEVICES=$r python prune_wan.py calib \
      --model_path "$MODEL" --hessian_dir runs/hessians --num_samples 100 &
  done
  wait
  python prune_wan.py merge --hessian_dir runs/hessians
fi

for cfg in $CONFIGS; do
  method=${cfg%%_s*}; sp=${cfg##*_s}
  if [ "$cfg" != dense ] && [ ! -f "runs/$cfg/transformer.safetensors" ]; then
    echo "== prune $cfg =="
    if [ "$method" = obs ]; then
      python prune_wan.py prune --method obs --sparsity "0.${sp}" \
        --hessian_dir runs/hessians --out_dir "runs/$cfg"
    else
      python prune_wan.py prune --method l1 --sparsity "0.${sp}" --out_dir "runs/$cfg"
    fi
  fi

  extra=""; [ "$cfg" != dense ] && extra="--prune_dir runs/$cfg"

  echo "== generate $cfg (SC/DD/AQ/IQ prompts) =="
  for r in $(seq 0 $((NGPU - 1))); do
    RANK=$r WORLD_SIZE=$NGPU CUDA_VISIBLE_DEVICES=$r \
      python generate.py --model_path "$MODEL" $extra --out_dir "videos/$cfg" \
        --full_info "$FULL_INFO" --dims "$DIMS_SC" --indices "$INDICES" &
  done
  wait

  echo "== generate $cfg (background-consistency prompts) =="
  for r in $(seq 0 $((NGPU - 1))); do
    RANK=$r WORLD_SIZE=$NGPU CUDA_VISIBLE_DEVICES=$r \
      python generate.py --model_path "$MODEL" $extra --out_dir "videos/$cfg" \
        --full_info "$FULL_INFO" --dims "$DIMS_BC" --indices "$INDICES" &
  done
  wait
done

echo "== evaluate =="
python scripts/vbench_eval.py --configs "$(echo $CONFIGS | tr ' ' ',')" \
  --dims subject_consistency,background_consistency,motion_smoothness,dynamic_degree,aesthetic_quality,imaging_quality
echo ALL_DONE
