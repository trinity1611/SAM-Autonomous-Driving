"""
SAM2 Model Wrapper for Fine-tuning
"""
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class SAM2Wrapper(nn.Module):
    """
    Wrapper for SAM2 model to enable fine-tuning.
    
    This wrapper handles:
    - Loading pretrained SAM2 checkpoints
    - Freezing/unfreezing layers
    - Forward pass with prompts
    - Loss computation
    """
    
    def __init__(
        self,
        model_type: str = "sam2_hiera_tiny",
        checkpoint_path: Optional[str] = None,
        freeze_image_encoder: bool = True,
        device: str = "cuda",
    ):
        """
        Initialize SAM2 wrapper.
        
        Args:
            model_type: Type of SAM2 model (tiny, small, base_plus, large)
            checkpoint_path: Path to pretrained checkpoint
            freeze_image_encoder: Whether to freeze the image encoder
            device: Device to use
        """
        super().__init__()
        
        self.model_type = model_type
        self.device = device
        self.freeze_image_encoder = freeze_image_encoder
        
        # Try to import SAM2
        self.sam2_available = self._check_sam2_available()
        
        if self.sam2_available and checkpoint_path:
            self._load_sam2_model(checkpoint_path)
        else:
            # Create a simplified model for testing without SAM2
            self._create_simple_model()
    
    def _check_sam2_available(self) -> bool:
        """Check if SAM2 is installed."""
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            return True
        except ImportError:
            print("SAM2 not found. Using simplified model for testing.")
            print("To install SAM2, run: pip install git+https://github.com/facebookresearch/segment-anything-2.git")
            return False
    
    def _load_sam2_model(self, checkpoint_path: str):
        """Load SAM2 model from checkpoint."""
        from sam2.build_sam import build_sam2
        
        # Model config mapping
        config_map = {
            "sam2_hiera_tiny": "sam2_hiera_t.yaml",
            "sam2_hiera_small": "sam2_hiera_s.yaml", 
            "sam2_hiera_base_plus": "sam2_hiera_b+.yaml",
            "sam2_hiera_large": "sam2_hiera_l.yaml",
        }
        
        config = config_map.get(self.model_type, "sam2_hiera_t.yaml")
        
        self.sam2 = build_sam2(config, checkpoint_path)
        self.sam2.to(self.device)
        
        # Freeze image encoder if specified
        if self.freeze_image_encoder:
            for param in self.sam2.image_encoder.parameters():
                param.requires_grad = False
        
        # Keep mask decoder and prompt encoder trainable
        for param in self.sam2.mask_decoder.parameters():
            param.requires_grad = True
        for param in self.sam2.prompt_encoder.parameters():
            param.requires_grad = True
    
    def _create_simple_model(self):
        """Create a simplified segmentation model for testing."""
        # Simple encoder-decoder for testing
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 1, 4, stride=2, padding=1),
        )
    
    def forward(
        self,
        images: torch.Tensor,
        point_coords: Optional[List[torch.Tensor]] = None,
        point_labels: Optional[List[torch.Tensor]] = None,
        boxes: Optional[List[torch.Tensor]] = None,
        mask_inputs: Optional[List[torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            images: (B, 3, H, W) batch of images
            point_coords: List of (N, P, 2) point coordinates per image
            point_labels: List of (N, P) point labels per image
            boxes: List of (N, 4) boxes per image
            mask_inputs: Optional mask inputs
            
        Returns:
            Dictionary with masks and iou_predictions
        """
        if self.sam2_available and hasattr(self, 'sam2'):
            return self._forward_sam2(images, point_coords, point_labels, boxes)
        else:
            return self._forward_simple(images)
    
    def _forward_sam2(
        self,
        images: torch.Tensor,
        point_coords: Optional[List[torch.Tensor]],
        point_labels: Optional[List[torch.Tensor]],
        boxes: Optional[List[torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with real SAM2."""
        batch_size = images.shape[0]
        all_masks = []
        all_ious = []
        
        for i in range(batch_size):
            image = images[i]
            
            # Get image embeddings
            image_embedding = self.sam2.image_encoder(image.unsqueeze(0))
            
            # Get prompts for this image
            if boxes is not None and len(boxes) > i and boxes[i].shape[0] > 0:
                box_prompt = boxes[i]
            else:
                box_prompt = None
            
            if point_coords is not None and len(point_coords) > i:
                points = point_coords[i]
                labels = point_labels[i] if point_labels else None
            else:
                points = None
                labels = None
            
            # Encode prompts
            sparse_embeddings, dense_embeddings = self.sam2.prompt_encoder(
                points=(points, labels) if points is not None else None,
                boxes=box_prompt,
                masks=None,
            )
            
            # Decode masks
            masks, iou_predictions, _ = self.sam2.mask_decoder(
                image_embeddings=image_embedding,
                image_pe=self.sam2.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )
            
            all_masks.append(masks)
            all_ious.append(iou_predictions)
        
        return {
            "masks": all_masks,
            "iou_predictions": all_ious,
        }
    
    def _forward_simple(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass with simple model."""
        features = self.encoder(images)
        masks = self.decoder(features)
        masks = F.interpolate(masks, size=images.shape[-2:], mode='bilinear', align_corners=False)
        
        return {
            "masks": [masks[i:i+1] for i in range(masks.shape[0])],
            "iou_predictions": [torch.ones(1, 1, device=images.device) for _ in range(masks.shape[0])],
        }
    
    def get_trainable_params(self) -> List[nn.Parameter]:
        """Get list of trainable parameters."""
        if self.sam2_available and hasattr(self, 'sam2'):
            params = []
            params.extend(self.sam2.mask_decoder.parameters())
            params.extend(self.sam2.prompt_encoder.parameters())
            if not self.freeze_image_encoder:
                params.extend(self.sam2.image_encoder.parameters())
            return params
        else:
            return list(self.parameters())


class DiceLoss(nn.Module):
    """Dice loss for segmentation."""
    
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1 - dice


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance."""
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pred_prob = torch.sigmoid(pred)
        
        p_t = pred_prob * target + (1 - pred_prob) * (1 - target)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        
        return (focal_weight * bce).mean()


class CombinedLoss(nn.Module):
    """Combined loss for SAM training."""
    
    def __init__(
        self,
        dice_weight: float = 1.0,
        focal_weight: float = 20.0,
        iou_weight: float = 1.0,
    ):
        super().__init__()
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.iou_weight = iou_weight
    
    def forward(
        self,
        pred_masks: List[torch.Tensor],
        target_masks: List[torch.Tensor],
        iou_predictions: Optional[List[torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            pred_masks: List of predicted masks per image
            target_masks: List of target masks per image
            iou_predictions: Optional IoU predictions
            
        Returns:
            Dictionary with loss components
        """
        total_dice = 0
        total_focal = 0
        total_iou = 0
        count = 0
        
        for pred, target in zip(pred_masks, target_masks):
            if pred.shape != target.shape:
                # Resize prediction to match target
                pred = F.interpolate(
                    pred.unsqueeze(0) if pred.dim() == 3 else pred,
                    size=target.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)
            
            # Ensure same number of masks
            num_masks = min(pred.shape[0], target.shape[0])
            pred = pred[:num_masks]
            target = target[:num_masks]
            
            for i in range(num_masks):
                total_dice += self.dice_loss(pred[i], target[i])
                total_focal += self.focal_loss(pred[i], target[i])
                count += 1
        
        if count == 0:
            return {
                "loss": torch.tensor(0.0, requires_grad=True),
                "dice_loss": torch.tensor(0.0),
                "focal_loss": torch.tensor(0.0),
            }
        
        dice_loss = total_dice / count
        focal_loss = total_focal / count
        
        total_loss = self.dice_weight * dice_loss + self.focal_weight * focal_loss
        
        return {
            "loss": total_loss,
            "dice_loss": dice_loss,
            "focal_loss": focal_loss,
        }


def download_sam2_checkpoint(model_type: str = "sam2_hiera_tiny", save_dir: str = "checkpoints"):
    """Download SAM2 checkpoint."""
    import urllib.request
    
    checkpoints = {
        "sam2_hiera_tiny": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt",
        "sam2_hiera_small": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt",
        "sam2_hiera_base_plus": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt",
        "sam2_hiera_large": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt",
    }
    
    url = checkpoints.get(model_type)
    if not url:
        raise ValueError(f"Unknown model type: {model_type}")
    
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True)
    
    filename = url.split("/")[-1]
    filepath = save_path / filename
    
    if filepath.exists():
        print(f"Checkpoint already exists: {filepath}")
        return str(filepath)
    
    print(f"Downloading {model_type} checkpoint...")
    urllib.request.urlretrieve(url, filepath)
    print(f"Downloaded to: {filepath}")
    
    return str(filepath)
