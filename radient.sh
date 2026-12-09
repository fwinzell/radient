#!/bin/bash
#SBATCH --qos=low
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --no-container-entrypoint
#SBATCH --output=/home/%u/logs/slurm-%j.out 
#SBATCH --container-mounts=/data/pathology/projects/:/data/pathology/projects/,/data/pa_cpgarchive/:/data/pa_cpgarchive/,/data/oncology/:/data/oncology/
##SBATCH --container-image="dockerdex.umcn.nl:5005#fwinzell/ct_fms:latest"
#SBATCH --container-image="dockerdex.umcn.nl:5005#fwinzell/radient:latest"
##SBATCH --container-image="dockerdex.umcn.nl:5005/diag/base-images:base-pt2.7.1"

PROJECT_USER="filip"
PROJECT_ROOT="/data/pathology/projects/filip/code/"


SCRIPT_PATH="$PROJECT_ROOT"/radient/feature_extraction.py
IMG_DIR="/data/oncology/experiments/sarah_kidney_abnormality_segmentation/datasets/TCGA-KIRP/"
COHORT="kirp"
# Optional segmentations folder
# If you do not want to use segmentations, remember to remove the --use_segmentations flag from the python call below
SEGMENTATIONS="/data/oncology/experiments/sarah_kidney_abnormality_segmentation/datasets/TCGA-KIRC/onco_segmentations"

WORKLIST_PATH="/data/pathology/projects/filip/cohorts/radient_worklists/tcga_kirc_with_segmentations.csv"
SAVE_DIR="/data/pathology/projects/filip/cohorts/tcga/features/radiology/radient/tcga_$COHORT"

if [ ! -f "$WORKLIST_PATH" ]; then
    echo "Could not find worklist, generating new ..."
    python3 "$PROJECT_ROOT/radient/create_worklist.py" \
        "$IMG_DIR" \
        "$WORKLIST_PATH" \
        --ext ".mha" \
        --keywords_avoid "AI segmentation" 
fi



mkdir -p "$HOME/logs"


# -------- Setup cache strategy: temp download + persistent storage --------

PERSISTENT_CACHE_DIR="/data/pathology/projects/${PROJECT_USER}/.cache"

echo "Creating temporary cache directory inside container..."
TEMP_CACHE_DIR=$(python3 -c "import tempfile; print(tempfile.mkdtemp(prefix='trident_cache_'))")

echo "Cache directories:"
echo "  Temporary cache (container): $TEMP_CACHE_DIR"
echo "  Persistent cache (storage): $PERSISTENT_CACHE_DIR"

# Set environment variables to use temp cache
export HF_HOME="$TEMP_CACHE_DIR/huggingface"
export TORCH_HOME="$TEMP_CACHE_DIR/torch"
export TRANSFORMERS_CACHE="$TEMP_CACHE_DIR/huggingface"
export TRIDENT_CACHE_DIR="$TEMP_CACHE_DIR/ct_fms"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$TRIDENT_CACHE_DIR"

# Create persistent cache directories and copy existing cache if available
mkdir -p "$PERSISTENT_CACHE_DIR/huggingface" "$PERSISTENT_CACHE_DIR/torch" "$PERSISTENT_CACHE_DIR/ct_fms" 2>/dev/null || true

echo "Checking for existing cache in persistent storage..."
if [ -d "$PERSISTENT_CACHE_DIR/huggingface" ] && [ "$(ls -A $PERSISTENT_CACHE_DIR/huggingface 2>/dev/null)" ]; then
    echo "  Found existing HuggingFace cache, copying to container temp location..."
    cp -r "$PERSISTENT_CACHE_DIR/huggingface"/* "$HF_HOME/" 2>/dev/null || true
fi

if [ -d "$PERSISTENT_CACHE_DIR/torch" ] && [ "$(ls -A $PERSISTENT_CACHE_DIR/torch 2>/dev/null)" ]; then
    echo "  Found existing PyTorch cache, copying to container temp location..."
    cp -r "$PERSISTENT_CACHE_DIR/torch"/* "$TORCH_HOME/" 2>/dev/null || true
fi

# Currently supports: curia, tap-ct-2d, tap-ct-3d, merlin, nnfoundation-cnn, nnfoundation-vit and renalclip
all_fms=(nnfoundation-vit renalclip curia-2 tap-ct-2d tap-ct-3d nnfoundation-cnn curia merlin)
python3 "$SCRIPT_PATH" \
    --img_dir "$IMG_DIR" \
    --use_segmentations \
    --segmentation_mode "external" \
    --save_dir "$SAVE_DIR" \
    --worklist_csv "$WORKLIST_PATH" \
    --fm_list "${all_fms[@]}" \
    --save_type h5 \
    --hf_token_path "$PROJECT_ROOT/hf_token.txt" \
    --dataset_config_file "$PROJECT_ROOT/radient/config/tcga_kidney.yaml" \
    --model_config_file "$PROJECT_ROOT/radient/config/model_configs.yaml"
