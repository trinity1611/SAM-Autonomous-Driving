"""
Test NuScenes Data Loading and Visualization
Run this script to verify the data pipeline works correctly.
"""
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend for display
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from collections import Counter


def test_nuscenes_devkit():
    """Test loading NuScenes with the official devkit."""
    print("=" * 60)
    print("Testing NuScenes DevKit")
    print("=" * 60)
    
    from nuscenes.nuscenes import NuScenes
    
    nusc = NuScenes(version='v1.0-mini', dataroot='archive', verbose=True)
    
    print(f"\n NuScenes loaded successfully!")
    print(f"   Scenes: {len(nusc.scene)}")
    print(f"   Samples: {len(nusc.sample)}")
    print(f"   Annotations: {len(nusc.sample_annotation)}")
    
    return nusc


def visualize_sample(nusc, sample_idx=0, save_path=None):
    """Visualize a sample from NuScenes."""
    print("\n" + "=" * 60)
    print("Visualizing Sample")
    print("=" * 60)
    
    sample = nusc.sample[sample_idx]
    cam_token = sample['data']['CAM_FRONT']
    cam_data = nusc.get('sample_data', cam_token)
    
    # Load image
    img_path = f"archive/{cam_data['filename']}"
    img = Image.open(img_path)
    
    # Get categories
    categories = []
    for ann_token in sample['anns']:
        ann = nusc.get('sample_annotation', ann_token)
        categories.append(ann['category_name'])
    
    cat_counts = Counter(categories)
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    ax.imshow(img)
    ax.set_title(f"NuScenes Sample | Camera: CAM_FRONT | {len(sample['anns'])} annotations")
    ax.axis('off')
    
    # Add legend
    legend_text = "\n".join([f"{cat}: {count}" for cat, count in cat_counts.most_common(5)])
    ax.text(10, 50, legend_text, fontsize=10, color='white',
            bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f" Saved visualization to {save_path}")
    
    plt.tight_layout()
    plt.show()
    
    print(f"   Image size: {img.size}")
    print(f"   Annotations: {len(sample['anns'])}")
    
    return sample


def test_custom_dataset():
    """Test our custom SAM dataset."""
    print("\n" + "=" * 60)
    print("Testing Custom SAM Dataset")
    print("=" * 60)
    
    from src.dataset import NuScenesSAMDataset
    
    dataset = NuScenesSAMDataset(
        dataroot='archive',
        version='v1.0-mini',
        split='train',
        cameras=['CAM_FRONT'],
        max_samples=10
    )
    
    print(f" Dataset created successfully!")
    print(f"   Size: {len(dataset)} samples")
    
    # Get a sample
    sample = dataset[0]
    print(f"\n   Sample keys: {list(sample.keys())}")
    print(f"   Image shape: {sample['image'].shape}")
    print(f"   Number of boxes: {sample['boxes'].shape[0]}")
    print(f"   Point coords shape: {sample['point_coords'].shape}")
    
    return dataset, sample


def visualize_processed_sample(sample, save_path=None):
    """Visualize a preprocessed sample ready for SAM."""
    print("\n" + "=" * 60)
    print("Visualizing Preprocessed Sample")
    print("=" * 60)
    
    # Denormalize image for display
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_display = sample['image'] * std + mean
    img_display = img_display.permute(1, 2, 0).numpy()
    img_display = np.clip(img_display, 0, 1)
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(img_display)
    
    # Draw boxes
    colors = ['lime', 'cyan', 'magenta', 'yellow', 'red', 'blue']
    for i, box in enumerate(sample['boxes']):
        x1, y1, x2, y2 = box.numpy()
        color = colors[i % len(colors)]
        rect = plt.Rectangle((x1, y1), x2-x1, y2-y1,
                            fill=False, edgecolor=color, linewidth=2)
        ax.add_patch(rect)
    
    # Draw point prompts
    for points in sample['point_coords']:
        for pt in points:
            ax.scatter(pt[0], pt[1], c='red', s=150, marker='*', 
                      edgecolors='white', linewidths=1)
    
    ax.set_title(f"Preprocessed for SAM (1024x1024) - {sample['boxes'].shape[0]} objects")
    ax.axis('off')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f" Saved visualization to {save_path}")
    
    plt.tight_layout()
    plt.show()


def main():
    """Run all tests."""
    print("\n NuScenes + SAM2 Data Pipeline Test\n")
    
    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Test 1: NuScenes DevKit
    try:
        nusc = test_nuscenes_devkit()
        visualize_sample(nusc, save_path=results_dir / "nuscenes_sample.png")
    except Exception as e:
        print(f" NuScenes DevKit test failed: {e}")
        return
    
    # Test 2: Custom Dataset
    try:
        dataset, sample = test_custom_dataset()
        visualize_processed_sample(sample, save_path=results_dir / "sam_preprocessed.png")
    except Exception as e:
        print(f" Custom dataset test failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "=" * 60)
    print(" All tests passed!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Download SAM2 checkpoint: python train.py --download_checkpoint")
    print("2. Run training: python train.py --epochs 10 --batch_size 2")
    print("3. Run inference: python inference.py --image <path>")


if __name__ == "__main__":
    main()
