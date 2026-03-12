#!/usr/bin/env bash
set -euo pipefail

WORK_ROOT="/home/gongchuanjie/work"
FINETUNE_ROOT="$WORK_ROOT/SAM3_finetune"
SAM3_ROOT="$WORK_ROOT/SAM3_reproduce/sam3"
CONDA_SH="/home/gongchuanjie/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="sam3"

CONFIG_TEMPLATE_REL="configs/bbox_only_min_valid_eval.yaml"
DEFAULT_CKPT="$SAM3_ROOT/weights/sam3.pt"
CHECKPOINT_PATH="${1:-$DEFAULT_CKPT}"
TMP_CONFIG_NAME=".tmp_bbox_only_min_valid_eval_$$.yaml"
TMP_CONFIG_PATH="$SAM3_ROOT/sam3/train/configs/$TMP_CONFIG_NAME"

if [[ ! -f "$CHECKPOINT_PATH" ]]; then
	echo "Weights file not found: $CHECKPOINT_PATH" >&2
	echo "Usage: bash $0 /path/to/sam3.pt" >&2
	exit 1
fi

trap 'rm -f "$TMP_CONFIG_PATH"' EXIT

source "$CONDA_SH"
conda activate "$CONDA_ENV_NAME"

sed "s#^  checkpoint_path: .*#  checkpoint_path: \"$CHECKPOINT_PATH\"#" \
	"$SAM3_ROOT/sam3/train/$CONFIG_TEMPLATE_REL" > "$TMP_CONFIG_PATH"

cd "$SAM3_ROOT"
export PYTHONPATH="$SAM3_ROOT${PYTHONPATH:+:$PYTHONPATH}"

python -m sam3.train.train \
	-c "configs/$TMP_CONFIG_NAME" \
	--use-cluster 0 \
	--num-gpus 1