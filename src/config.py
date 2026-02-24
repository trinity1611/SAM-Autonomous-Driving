"""
Configuration for NuScenes SAM2 Segmentation Project
"""
import os
from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================
PROJECT_ROOT = Path(__file__).parent
DATA_ROOT = PROJECT_ROOT / "archive"
NUSCENES_ROOT = DATA_ROOT  # NuScenes data location
PROCESSED_ROOT = PROJECT_ROOT / "processed"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

# Create directories
PROCESSED_ROOT.mkdir(exist_ok=True)
CHECKPOINTS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# =============================================================================
# NUSCENES SETTINGS
# =============================================================================
NUSCENES_VERSION = "v1.0-mini"

# Camera sensors to use (all 6 cameras)
CAMERA_SENSORS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT", 
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]

# Object categories to segment (from NuScenes)
CATEGORIES = [
    "vehicle.car",
    "vehicle.truck",
    "vehicle.bus",
    "vehicle.motorcycle",
    "vehicle.bicycle",
    "human.pedestrian",
    "movable_object.barrier",
    "movable_object.trafficcone",
]

# Category to ID mapping
CATEGORY_TO_ID = {cat: idx + 1 for idx, cat in enumerate(CATEGORIES)}
ID_TO_CATEGORY = {v: k for k, v in CATEGORY_TO_ID.items()}

# =============================================================================
# SAM2 MODEL SETTINGS
# =============================================================================
SAM2_MODEL_TYPE = "sam2_hiera_tiny"  # Options: tiny, small, base_plus, large
SAM2_CHECKPOINT = None  # Will be set after downloading

# Image size for SAM2 (must be 1024x1024)
IMAGE_SIZE = 1024

# =============================================================================
# TRAINING SETTINGS
# =============================================================================
BATCH_SIZE = 2  # Adjust based on GPU memory (RTX 4060 has 8GB)
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 20
WARMUP_EPOCHS = 2

# Loss weights
DICE_LOSS_WEIGHT = 1.0
FOCAL_LOSS_WEIGHT = 20.0
IOU_LOSS_WEIGHT = 1.0

# Training prompts
NUM_POINTS_PER_MASK = 3  # Number of point prompts per mask
USE_BOX_PROMPTS = True   # Use bounding box prompts

# =============================================================================
# DATA SPLIT
# =============================================================================
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1

# =============================================================================
# MISC
# =============================================================================
SEED = 42
NUM_WORKERS = 4
DEVICE = "cuda"  # Will fallback to CPU if CUDA unavailable

# Colors for visualization (BGR format)
COLORS = [
    (255, 0, 0),      # Blue - car
    (0, 255, 0),      # Green - truck  
    (0, 0, 255),      # Red - bus
    (255, 255, 0),    # Cyan - motorcycle
    (255, 0, 255),    # Magenta - bicycle
    (0, 255, 255),    # Yellow - pedestrian
    (128, 128, 0),    # Olive - barrier
    (128, 0, 128),    # Purple - trafficcone
]
