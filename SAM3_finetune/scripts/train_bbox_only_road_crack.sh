#!/usr/bin/env bash
set -euo pipefail

WORK_ROOT="/home/gongchuanjie/work"
FINETUNE_ROOT="$WORK_ROOT/SAM3_finetune"
SAM3_ROOT="$WORK_ROOT/SAM3_reproduce/sam3"
CONDA_SH="/home/gongchuanjie/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="sam3"

INPUT_ROOT="$FINETUNE_ROOT/datasets/data/智慧交通/道路裂缝/道路裂缝/样本库"
OUTPUT_ROOT="$FINETUNE_ROOT/datasets/processed/road_crack_bbox_only"
CONFIG_NAME="configs/bbox_only_train.yaml"

source "$CONDA_SH"
conda activate "$CONDA_ENV_NAME"

# 数据集处理：已注释。如需重新生成数据，请取消下面三行的注释
# python "$FINETUNE_ROOT/scripts/prepare_bbox_only_dataset.py" \
#   --input-root "$INPUT_ROOT" \
#   --output-root "$OUTPUT_ROOT"

cd "$SAM3_ROOT"
export PYTHONPATH="$SAM3_ROOT${PYTHONPATH:+:$PYTHONPATH}"

python -m sam3.train.train \
  -c "$CONFIG_NAME" \
  --use-cluster 0 \
  --num-gpus 4