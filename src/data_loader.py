"""
NuScenes Data Loader Module
Handles loading images and annotations from NuScenes dataset.
"""
import os
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
from PIL import Image
import cv2

try:
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.geometry_utils import view_points, box_in_image
    from nuscenes.utils.data_classes import Box
    NUSCENES_AVAILABLE = True
except ImportError:
    NUSCENES_AVAILABLE = False
    print("Warning: nuscenes-devkit not installed. Run: pip install nuscenes-devkit")


class NuScenesDataLoader:
    """
    Data loader for NuScenes dataset.
    Extracts camera images and 2D bounding boxes for segmentation.
    """
    
    def __init__(
        self,
        dataroot: str,
        version: str = "v1.0-mini",
        camera_sensors: Optional[List[str]] = None,
        categories: Optional[List[str]] = None,
        verbose: bool = True
    ):
        """
        Initialize NuScenes data loader.
        
        Args:
            dataroot: Path to NuScenes dataset root
            version: Dataset version (v1.0-mini, v1.0-trainval, etc.)
            camera_sensors: List of camera sensors to use
            categories: List of object categories to include
            verbose: Whether to print loading progress
        """
        self.dataroot = Path(dataroot)
        self.version = version
        self.verbose = verbose
        
        # Default camera sensors
        self.camera_sensors = camera_sensors or [
            "CAM_FRONT",
            "CAM_FRONT_LEFT",
            "CAM_FRONT_RIGHT",
            "CAM_BACK",
            "CAM_BACK_LEFT",
            "CAM_BACK_RIGHT",
        ]
        
        # Default categories (main objects for autonomous driving)
        self.categories = categories or [
            "vehicle.car",
            "vehicle.truck",
            "vehicle.bus",
            "vehicle.motorcycle",
            "vehicle.bicycle",
            "human.pedestrian.adult",
            "human.pedestrian.child",
            "human.pedestrian.construction_worker",
            "human.pedestrian.police_officer",
        ]
        
        # Initialize NuScenes
        if NUSCENES_AVAILABLE:
            self.nusc = NuScenes(
                version=version,
                dataroot=str(self.dataroot),
                verbose=verbose
            )
        else:
            self.nusc = None
            self._load_from_json()
    
    def _load_from_json(self):
        """Load annotations directly from JSON files if devkit unavailable."""
        json_dir = self.dataroot / self.version
        
        with open(json_dir / "sample.json", "r") as f:
            self.samples = json.load(f)
        
        with open(json_dir / "sample_data.json", "r") as f:
            self.sample_data = {sd["token"]: sd for sd in json.load(f)}
        
        with open(json_dir / "sample_annotation.json", "r") as f:
            self.annotations = json.load(f)
        
        with open(json_dir / "instance.json", "r") as f:
            self.instances = {i["token"]: i for i in json.load(f)}
        
        with open(json_dir / "category.json", "r") as f:
            self.categories_data = {c["token"]: c for c in json.load(f)}
        
        with open(json_dir / "calibrated_sensor.json", "r") as f:
            self.calibrated_sensors = {cs["token"]: cs for cs in json.load(f)}
        
        with open(json_dir / "sensor.json", "r") as f:
            self.sensors = {s["token"]: s for s in json.load(f)}
        
        with open(json_dir / "ego_pose.json", "r") as f:
            self.ego_poses = {ep["token"]: ep for ep in json.load(f)}
    
    def get_all_samples(self) -> List[Dict]:
        """
        Get all sample tokens from the dataset.
        Each sample represents a synchronized sensor sweep.
        
        Returns:
            List of sample dictionaries
        """
        if self.nusc:
            return self.nusc.sample
        return self.samples
    
    def get_camera_data(
        self,
        sample_token: str,
        camera: str = "CAM_FRONT"
    ) -> Tuple[np.ndarray, str, Dict]:
        """
        Get camera image and metadata for a sample.
        
        Args:
            sample_token: Token of the sample
            camera: Camera sensor name
            
        Returns:
            Tuple of (image array, image path, sample_data dict)
        """
        if self.nusc:
            sample = self.nusc.get("sample", sample_token)
            cam_data = self.nusc.get("sample_data", sample["data"][camera])
            img_path = self.dataroot / cam_data["filename"]
        else:
            # Find sample
            sample = next(s for s in self.samples if s["token"] == sample_token)
            # Find camera sample_data
            cam_token = sample["data"][camera]
            cam_data = self.sample_data[cam_token]
            img_path = self.dataroot / cam_data["filename"]
        
        # Load image
        image = np.array(Image.open(img_path))
        
        return image, str(img_path), cam_data
    
    def get_2d_boxes(
        self,
        sample_token: str,
        camera: str = "CAM_FRONT"
    ) -> List[Dict]:
        """
        Get 2D bounding boxes projected from 3D annotations.
        
        Args:
            sample_token: Token of the sample
            camera: Camera sensor name
            
        Returns:
            List of dictionaries with box info:
                - bbox: [x1, y1, x2, y2]
                - category: object category name
                - instance_token: unique instance ID
        """
        boxes_2d = []
        
        if self.nusc:
            sample = self.nusc.get("sample", sample_token)
            cam_data = self.nusc.get("sample_data", sample["data"][camera])
            
            # Get calibration
            cs_record = self.nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])
            ego_pose = self.nusc.get("ego_pose", cam_data["ego_pose_token"])
            camera_intrinsic = np.array(cs_record["camera_intrinsic"])
            
            # Image dimensions
            img_path = self.dataroot / cam_data["filename"]
            img = Image.open(img_path)
            img_w, img_h = img.size
            
            # Get annotations for this sample
            for ann_token in sample["anns"]:
                ann = self.nusc.get("sample_annotation", ann_token)
                category = ann["category_name"]
                
                # Filter by categories
                if not any(cat in category for cat in self.categories):
                    continue
                
                # Create 3D box
                box = Box(
                    ann["translation"],
                    ann["size"],
                    orientation=ann["rotation"]
                )
                
                # Move box to sensor coordinates
                box.translate(-np.array(ego_pose["translation"]))
                box.rotate(np.quaternion(*ego_pose["rotation"]).inverse)
                box.translate(-np.array(cs_record["translation"]))
                box.rotate(np.quaternion(*cs_record["rotation"]).inverse)
                
                # Check if box is in front of camera
                if box.center[2] <= 0:
                    continue
                
                # Project to 2D
                corners = view_points(box.corners(), camera_intrinsic, normalize=True)[:2, :]
                
                # Get 2D bounding box
                x1, y1 = corners.min(axis=1)
                x2, y2 = corners.max(axis=1)
                
                # Clip to image bounds
                x1 = max(0, min(x1, img_w))
                y1 = max(0, min(y1, img_h))
                x2 = max(0, min(x2, img_w))
                y2 = max(0, min(y2, img_h))
                
                # Skip if box is too small or outside image
                if x2 - x1 < 10 or y2 - y1 < 10:
                    continue
                if x1 >= img_w or y1 >= img_h or x2 <= 0 or y2 <= 0:
                    continue
                
                boxes_2d.append({
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "category": category,
                    "instance_token": ann["instance_token"],
                    "visibility": ann.get("visibility_token", "4"),
                })
        
        return boxes_2d
    
    def create_segmentation_mask(
        self,
        image_shape: Tuple[int, int],
        boxes: List[Dict],
        category_to_id: Optional[Dict] = None
    ) -> np.ndarray:
        """
        Create a segmentation mask from 2D bounding boxes.
        
        Note: This creates approximate masks from boxes.
        For true segmentation, you'd need instance masks.
        
        Args:
            image_shape: (height, width) of image
            boxes: List of box dictionaries from get_2d_boxes
            category_to_id: Mapping from category to class ID
            
        Returns:
            Segmentation mask array (H, W)
        """
        if category_to_id is None:
            # Create default mapping
            unique_cats = list(set(b["category"] for b in boxes))
            category_to_id = {cat: idx + 1 for idx, cat in enumerate(unique_cats)}
        
        mask = np.zeros(image_shape[:2], dtype=np.uint8)
        
        for box in boxes:
            x1, y1, x2, y2 = [int(c) for c in box["bbox"]]
            cat = box["category"]
            
            # Find matching category
            class_id = 0
            for cat_pattern, cid in category_to_id.items():
                if cat_pattern in cat or cat in cat_pattern:
                    class_id = cid
                    break
            
            if class_id > 0:
                mask[y1:y2, x1:x2] = class_id
        
        return mask
    
    def prepare_sam_training_sample(
        self,
        sample_token: str,
        camera: str = "CAM_FRONT",
        target_size: int = 1024
    ) -> Optional[Dict]:
        """
        Prepare a training sample for SAM2.
        
        Args:
            sample_token: Sample token
            camera: Camera sensor
            target_size: Target image size for SAM
            
        Returns:
            Dictionary with image, masks, boxes, and prompts
        """
        # Get image
        image, img_path, _ = self.get_camera_data(sample_token, camera)
        
        # Get 2D boxes
        boxes = self.get_2d_boxes(sample_token, camera)
        
        if len(boxes) == 0:
            return None
        
        # Original size
        orig_h, orig_w = image.shape[:2]
        
        # Resize image
        image_resized = cv2.resize(image, (target_size, target_size))
        
        # Scale factors
        scale_x = target_size / orig_w
        scale_y = target_size / orig_h
        
        # Scale boxes
        scaled_boxes = []
        for box in boxes:
            x1, y1, x2, y2 = box["bbox"]
            scaled_boxes.append({
                "bbox": [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y],
                "category": box["category"],
                "instance_token": box["instance_token"],
            })
        
        # Generate point prompts (center of each box)
        point_prompts = []
        for box in scaled_boxes:
            x1, y1, x2, y2 = box["bbox"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            point_prompts.append({
                "point": [cx, cy],
                "label": 1,  # Foreground
                "instance_token": box["instance_token"],
            })
        
        return {
            "image": image_resized,
            "image_path": img_path,
            "boxes": scaled_boxes,
            "point_prompts": point_prompts,
            "original_size": (orig_h, orig_w),
            "sample_token": sample_token,
            "camera": camera,
        }
    
    def get_dataset_stats(self) -> Dict:
        """Get statistics about the loaded dataset."""
        if self.nusc:
            return {
                "num_scenes": len(self.nusc.scene),
                "num_samples": len(self.nusc.sample),
                "num_annotations": len(self.nusc.sample_annotation),
                "cameras": self.camera_sensors,
                "version": self.version,
            }
        return {
            "num_samples": len(self.samples),
            "version": self.version,
        }


def test_data_loader():
    """Test the data loader."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from config import NUSCENES_ROOT, NUSCENES_VERSION
    
    print("Testing NuScenes Data Loader...")
    print(f"Data root: {NUSCENES_ROOT}")
    
    loader = NuScenesDataLoader(
        dataroot=str(NUSCENES_ROOT),
        version=NUSCENES_VERSION,
        verbose=True
    )
    
    stats = loader.get_dataset_stats()
    print(f"\nDataset Stats: {stats}")
    
    # Get first sample
    samples = loader.get_all_samples()
    if samples:
        sample = samples[0]
        token = sample["token"]
        print(f"\nFirst sample token: {token}")
        
        # Get camera data
        image, path, _ = loader.get_camera_data(token, "CAM_FRONT")
        print(f"Image shape: {image.shape}")
        print(f"Image path: {path}")
        
        # Get boxes
        boxes = loader.get_2d_boxes(token, "CAM_FRONT")
        print(f"Number of 2D boxes: {len(boxes)}")
        
        if boxes:
            print(f"First box: {boxes[0]}")


if __name__ == "__main__":
    test_data_loader()
