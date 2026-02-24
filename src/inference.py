"""
Inference Script for SAM2 on NuScenes Images
"""
import os
import sys
import argparse
from pathlib import Path

import torch
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import NUSCENES_ROOT, CHECKPOINTS_DIR, RESULTS_DIR, IMAGE_SIZE
from src.model import SAM2Wrapper


def load_image(image_path: str, target_size: int = 1024) -> tuple:
    """Load and preprocess image."""
    image = Image.open(image_path).convert("RGB")
    original_size = image.size  # (W, H)
    
    # Resize
    image_resized = image.resize((target_size, target_size))
    image_np = np.array(image_resized)
    
    # Convert to tensor and normalize
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image_tensor = (image_tensor - mean) / std
    
    return image_tensor, image_np, original_size


def show_mask(mask, ax, color=None, alpha=0.6):
    """Display mask overlay."""
    if color is None:
        color = np.array([30/255, 144/255, 255/255, alpha])
    
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)


def show_points(coords, labels, ax, marker_size=200):
    """Display point prompts."""
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', 
               marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red',
               marker='*', s=marker_size, edgecolor='white', linewidth=1.25)


def show_box(box, ax, color='green'):
    """Display bounding box."""
    x0, y0, x1, y1 = box
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                 edgecolor=color, facecolor='none', lw=2))


def run_inference(
    model: SAM2Wrapper,
    image_path: str,
    point_prompts: list = None,
    box_prompts: list = None,
    output_path: str = None,
    device: str = "cuda",
):
    """
    Run segmentation inference on a single image.
    
    Args:
        model: SAM2 model wrapper
        image_path: Path to input image
        point_prompts: List of (x, y) coordinates for point prompts
        box_prompts: List of [x1, y1, x2, y2] for box prompts
        output_path: Path to save output visualization
        device: Device to use
    """
    # Load image
    image_tensor, image_np, original_size = load_image(image_path, IMAGE_SIZE)
    image_tensor = image_tensor.unsqueeze(0).to(device)
    
    # Prepare prompts
    if point_prompts is not None:
        point_coords = torch.tensor([point_prompts], dtype=torch.float32).to(device)
        point_labels = torch.ones(1, len(point_prompts), dtype=torch.int64).to(device)
    else:
        point_coords = None
        point_labels = None
    
    if box_prompts is not None:
        boxes = [torch.tensor(box_prompts, dtype=torch.float32).to(device)]
    else:
        boxes = None
    
    # Run inference
    model.eval()
    with torch.no_grad():
        outputs = model(
            image_tensor,
            point_coords=[point_coords] if point_coords is not None else None,
            point_labels=[point_labels] if point_labels is not None else None,
            boxes=boxes,
        )
    
    # Get masks
    masks = outputs["masks"][0]
    if isinstance(masks, torch.Tensor):
        masks = torch.sigmoid(masks).cpu().numpy()
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Original image
    axes[0].imshow(image_np)
    axes[0].set_title("Input Image")
    axes[0].axis("off")
    
    # Segmented image
    axes[1].imshow(image_np)
    
    # Overlay masks with different colors
    colors = [
        np.array([1, 0, 0, 0.5]),    # Red
        np.array([0, 1, 0, 0.5]),    # Green
        np.array([0, 0, 1, 0.5]),    # Blue
        np.array([1, 1, 0, 0.5]),    # Yellow
        np.array([1, 0, 1, 0.5]),    # Magenta
    ]
    
    for i, mask in enumerate(masks):
        if mask.ndim == 3:
            mask = mask[0]
        binary_mask = (mask > 0.5).astype(np.float32)
        color = colors[i % len(colors)]
        show_mask(binary_mask, axes[1], color=color)
    
    # Show prompts if provided
    if point_prompts is not None:
        show_points(np.array(point_prompts), np.ones(len(point_prompts)), axes[1])
    
    if box_prompts is not None:
        for box in box_prompts:
            show_box(box, axes[1])
    
    axes[1].set_title("Segmentation Result")
    axes[1].axis("off")
    
    plt.tight_layout()
    
    # Save or show
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved result to {output_path}")
    else:
        plt.show()
    
    plt.close()
    
    return masks


def main(args):
    """Main inference function."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    model = SAM2Wrapper(
        model_type=args.model_type,
        checkpoint_path=args.checkpoint,
        device=device,
    )
    model.to(device)
    model.eval()
    
    # Parse prompts
    point_prompts = None
    box_prompts = None
    
    if args.points:
        # Format: "x1,y1;x2,y2;..."
        point_prompts = []
        for p in args.points.split(";"):
            x, y = map(float, p.split(","))
            point_prompts.append([x, y])
    
    if args.boxes:
        # Format: "x1,y1,x2,y2;..."
        box_prompts = []
        for b in args.boxes.split(";"):
            coords = list(map(float, b.split(",")))
            box_prompts.append(coords)
    
    # If no prompts provided, use center point
    if point_prompts is None and box_prompts is None:
        point_prompts = [[IMAGE_SIZE // 2, IMAGE_SIZE // 2]]
        print(f"No prompts provided, using center point: {point_prompts}")
    
    # Run inference
    run_inference(
        model=model,
        image_path=args.image,
        point_prompts=point_prompts,
        box_prompts=box_prompts,
        output_path=args.output,
        device=device,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAM2 Inference on NuScenes")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--output", type=str, default=None, help="Path to save output")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--model_type", type=str, default="sam2_hiera_tiny")
    parser.add_argument("--points", type=str, default=None, 
                        help="Point prompts in format 'x1,y1;x2,y2'")
    parser.add_argument("--boxes", type=str, default=None,
                        help="Box prompts in format 'x1,y1,x2,y2;...'")
    
    args = parser.parse_args()
    main(args)
