from radient.RadiologyProcessor import RadiologyProcessor

from typing import List, Optional

import argparse
import torch
import numpy as np

from pydantic import BaseModel, ConfigDict
import yaml

class DatasetConfig(BaseModel):

    orientation: str = "RAS"
    modality: str = "ct"
    dataset_type: str = "volume"
    spatial_size: int = 512

    rel_pid_idx: int = 0
    segmentation_labels: List[int] = [1,2]

    batch_size: int = 1

    crop_size_mm: tuple[float, float, float] = (140.0, 140.0,160.0)
    target_size: tuple[int, int, int] = (32,128,128)
    target_spacing_xyz: Optional[tuple[float, float, float]] = None
    
    pad_value: Optional[float] = None
    fallback_mode: str = "center_crop"
    
    # Segmentation labels
    organ_label: int = 1
    lesion_label: int = 2
    
    # Minimum kidney component size in voxels
    min_organ_voxels: int = 1000
    return_metadata: bool = True

    @classmethod
    def from_yaml(cls, path: str | None = None) -> "DatasetConfig":
        if path is None:
            return cls()
        with open(path, "r") as f:
            yaml_dict = yaml.safe_load(f) or {}
        return cls(**yaml_dict)
    

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run feature extraction from radiology images")
    parser.add_argument('--save_dir', type=str, help="Path to the directory where the results of extracted features will be saved e.g. /data/pathology/projects/...",
                        default="/data/pathology/projects/filip/TCGA-data/features/radiology/")
    parser.add_argument('--img_dir', type=str, help="Legacy image directory option; input paths are read from the worklist CSV",
                        default="/data/oncology/experiments/sarah_kidney_abnormality_segmentation/datasets/TCGA-KIRC/")
    parser.add_argument('--root_dir', type=str, default=None,
                        help="Stable root used to derive patient IDs; defaults to the worklist paths' common path.")
    parser.add_argument('--worklist_csv', type=str, help="CSV with one image path per row; with --use_segmentations, column 1 is the image path and column 2 is its matching segmentation path.",
                        default="/data/pathology/projects/filip/TCGA-data/radiology_features/csv_files/ct_worklist.csv")
    parser.add_argument('--use_segmentations', action='store_true', help="Use segmentation-aware preprocessing. The worklist must have volume paths in column 1 and matching segmentation paths in column 2.")
    parser.add_argument('--segmentation_mode', choices=['none', 'external', 'totalsegmentator'], default=None, help="Segmentation source: none uses each whole volume, external reads worklist column 2, and totalsegmentator computes masks.")
    parser.add_argument('--totalsegmentator_rois', nargs='+', default=None, help="TotalSegmentator ROI names to combine, for example kidney kidney_cyst.")
    parser.add_argument('--totalsegmentator_task', default='total', help="TotalSegmentator task (default: total).")
    parser.add_argument('--totalsegmentator_fast', action='store_true', help="Use TotalSegmentator's faster, lower-resolution mode.")
    parser.add_argument('--allow_missing_segmentations', dest='allow_missing_segmentations', action='store_true', default=False, help="Allow blank or unavailable segmentation paths; affected cases use the dataset's no-segmentation fallback.")
    parser.add_argument('--fm_list', type=str, nargs='+', default=['merlin'], 
                        help="List of names of foundation models, Currently supports curia, tap-ct-2d, tap-ct-3d, merlin and renalclip.")
    parser.add_argument('--save_type', type=str, default="h5", help="Which file type to save the features in")
    parser.add_argument('--hf_token_path', type=str, default=None, help="Path to HuggingFace token for authentication. If not provided, will look for HF_TOKEN environment variable.")
    parser.add_argument('--model_config_file', type=str, default=None, help="YAML file with model-specific options keyed by foundation model name.")

    parser.add_argument('--dataset_config_file', type=str, default=None, help='Path to .yaml file with dataset config. If none default values will be used')

    return parser

def get_config():
    return build_parser().parse_args()

def load_dataset_config(config):
    dcfg = DatasetConfig.from_yaml(config.dataset_config_file)
    return dcfg.model_dump()


def load_model_configs(path):
    if path is None:
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def login_to_huggingface(path_to_token: Optional[str] = None):
    from huggingface_hub import login
    import os

    if path_to_token is not None:
        with open(path_to_token, 'r') as f:
            hf_token = f.read().strip()
    else:
        hf_token = os.getenv("HF_TOKEN")

    if hf_token is None:
        raise ValueError("HF_TOKEN environment variable not set")
    
    login(token=hf_token)

def main(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset_config = load_dataset_config(config)
    if config.root_dir is not None:
        dataset_config["root_dir"] = config.root_dir

    processor = RadiologyProcessor(
        save_dir=config.save_dir,
        worklist=config.worklist_csv,
        fms=config.fm_list,
        image_extension=".mha",
        use_segmentations=config.use_segmentations,
        segmentation_mode=config.segmentation_mode,
        totalsegmentator_rois=config.totalsegmentator_rois,
        totalsegmentator_task=config.totalsegmentator_task,
        totalsegmentator_fast=config.totalsegmentator_fast,
        allow_missing_segmentations=config.allow_missing_segmentations,
        dataset_config=dataset_config,
        model_configs=load_model_configs(config.model_config_file),
        save_thumbnails=True,
    )

    processor.run_all(device, config.save_type)


if __name__ == "__main__":
    config = get_config()
    login_to_huggingface(config.hf_token_path)
    main(config)   



"""
PROJECT_ROOT="/data/pathology/projects/filip/code"

python3 "$PROJECT_ROOT/radient/feature_extraction.py" \
  --worklist_csv "/data/pathology/projects/filip/cohorts/radient_worklists/tcga_kirc_with_segmentations.csv" \
  --save_dir "/data/pathology/projects/filip/cohorts/tcga/features/radiology/tcga_kirc" \
  --fm_list merlin \
  --save_type h5 \
  --hf_token_path "$PROJECT_ROOT/hf_token.txt" \
  --dataset_config_file "$PROJECT_ROOT/radient/config/tcga_kidney.yaml" \
  --segmentation_mode external \
  --use_segmentations \
   --dataset_config_file "$PROJECT_ROOT/radient/config/tcga_kidney.yaml"

"""
