"""
PyTorch Dataset for SAM2 Fine-tuning on NuScenes
"""
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2

from .data_loader import NuScenesDataLoader


class NuScenesSAMDataset(Dataset):
    """
    PyTorch Dataset for fine-tuning SAM2 on NuScenes camera images.
    """
    
    def __init__(
        self,
        dataroot: str,
        version: str = "v1.0-mini",
        split: str = "train",
        cameras: Optional[List[str]] = None,
        image_size: int = 1024,
        num_points: int = 3,
        use_box_prompt: bool = True,
        transform: Optional[Any] = None,
        max_samples: Optional[int] = None,
    ):
        """
        Initialize the dataset.
        
        Args:
            dataroot: Path to NuScenes data
            version: Dataset version
            split: 'train', 'val', or 'test'
            cameras: List of camera sensors to use
            image_size: Target size for SAM (1024)
            num_points: Number of point prompts per object
            use_box_prompt: Whether to use bounding box prompts
            transform: Optional augmentation transforms
            max_samples: Maximum number of samples to use
        """
        self.dataroot = Path(dataroot)
        self.version = version
        self.split = split
        self.image_size = image_size
        self.num_points = num_points
        self.use_box_prompt = use_box_prompt
        self.transform = transform
        
        self.cameras = cameras or ["CAM_FRONT"]
        
        # Initialize data loader
        self.loader = NuScenesDataLoader(
            dataroot=str(dataroot),
            version=version,
            verbose=False
        )
        
        # Get all samples
        all_samples = self.loader.get_all_samples()
        
        # Create sample list (sample_token, camera pairs)
        self.samples = []
        for sample in all_samples:
            for camera in self.cameras:
                self.samples.append((sample["token"], camera))
        
        # Split data
        random.seed(42)
        random.shuffle(self.samples)
        
        n_total = len(self.samples)
        n_train = int(0.8 * n_total)
        n_val = int(0.1 * n_total)
        
        if split == "train":
            self.samples = self.samples[:n_train]
        elif split == "val":
            self.samples = self.samples[n_train:n_train + n_val]
        else:  # test
            self.samples = self.samples[n_train + n_val:]
        
        # Limit samples if specified
        if max_samples:
            self.samples = self.samples[:max_samples]
        
        print(f"NuScenesSAMDataset [{split}]: {len(self.samples)} samples")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a training sample.
        
        Returns:
            Dictionary containing:
                - image: (3, H, W) normalized image tensor
                - boxes: (N, 4) bounding boxes [x1, y1, x2, y2]
                - point_coords: (N, num_points, 2) point coordinates
                - point_labels: (N, num_points) point labels (1=foreground)
                - mask_labels: (N, H, W) binary masks for each object
                - original_size: original image size
        """
        sample_token, camera = self.samples[idx]
        
        # Get data from loader
        data = self.loader.prepare_sam_training_sample(
            sample_token, camera, self.image_size
        )
        
        if data is None or len(data["boxes"]) == 0:
            # Return empty sample - will be filtered in collate
            return self._get_empty_sample()
        
        image = data["image"]
        boxes = data["boxes"]
        
        # Convert image to tensor (normalize to 0-1)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Normalize with ImageNet stats (SAM expects this)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = (image - mean) / std
        
        # Prepare boxes
        box_tensor = torch.tensor([b["bbox"] for b in boxes], dtype=torch.float32)
        
        # Generate point prompts
        point_coords = []
        point_labels = []
        
        for box in boxes:
            x1, y1, x2, y2 = box["bbox"]
            points = []
            labels = []
            
            # Center point
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            points.append([cx, cy])
            labels.append(1)
            
            # Additional random points inside box
            for _ in range(self.num_points - 1):
                px = random.uniform(x1 + (x2-x1)*0.2, x2 - (x2-x1)*0.2)
                py = random.uniform(y1 + (y2-y1)*0.2, y2 - (y2-y1)*0.2)
                points.append([px, py])
                labels.append(1)
            
            point_coords.append(points)
            point_labels.append(labels)
        
        point_coords = torch.tensor(point_coords, dtype=torch.float32)
        point_labels = torch.tensor(point_labels, dtype=torch.int64)
        
        # Create binary masks (approximate from boxes)
        masks = torch.zeros(len(boxes), self.image_size, self.image_size)
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = [int(c) for c in box["bbox"]]
            masks[i, y1:y2, x1:x2] = 1.0
        
        return {
            "image": image,
            "boxes": box_tensor,
            "point_coords": point_coords,
            "point_labels": point_labels,
            "mask_labels": masks,
            "original_size": torch.tensor(data["original_size"]),
            "sample_token": sample_token,
        }
    
    def _get_empty_sample(self) -> Dict[str, torch.Tensor]:
        """Return an empty sample for filtering."""
        return {
            "image": torch.zeros(3, self.image_size, self.image_size),
            "boxes": torch.zeros(0, 4),
            "point_coords": torch.zeros(0, self.num_points, 2),
            "point_labels": torch.zeros(0, self.num_points, dtype=torch.int64),
            "mask_labels": torch.zeros(0, self.image_size, self.image_size),
            "original_size": torch.tensor([0, 0]),
            "sample_token": "",
        }


def collate_fn(batch: List[Dict]) -> Dict[str, Any]:
    """
    Custom collate function for variable number of objects.
    """
    # Filter out empty samples
    batch = [b for b in batch if b["boxes"].shape[0] > 0]
    
    if len(batch) == 0:
        return None
    
    # Stack images
    images = torch.stack([b["image"] for b in batch])
    
    # Keep boxes, points, masks as lists (variable length)
    boxes = [b["boxes"] for b in batch]
    point_coords = [b["point_coords"] for b in batch]
    point_labels = [b["point_labels"] for b in batch]
    mask_labels = [b["mask_labels"] for b in batch]
    original_sizes = torch.stack([b["original_size"] for b in batch])
    
    return {
        "images": images,
        "boxes": boxes,
        "point_coords": point_coords,
        "point_labels": point_labels,
        "mask_labels": mask_labels,
        "original_sizes": original_sizes,
    }


def test_dataset():
    """Test the dataset."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from config import NUSCENES_ROOT, NUSCENES_VERSION
    
    print("Testing NuScenesSAMDataset...")
    
    dataset = NuScenesSAMDataset(
        dataroot=str(NUSCENES_ROOT),
        version=NUSCENES_VERSION,
        split="train",
        cameras=["CAM_FRONT"],
        max_samples=10
    )
    
    print(f"Dataset length: {len(dataset)}")
    
    # Get a sample
    sample = dataset[0]
    print(f"\nSample keys: {sample.keys()}")
    print(f"Image shape: {sample['image'].shape}")
    print(f"Boxes shape: {sample['boxes'].shape}")
    print(f"Point coords shape: {sample['point_coords'].shape}")
    print(f"Mask labels shape: {sample['mask_labels'].shape}")


if __name__ == "__main__":
    test_dataset()
