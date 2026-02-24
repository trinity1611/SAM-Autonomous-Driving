"""
Training Script for SAM2 Fine-tuning on NuScenes
"""
import os
import sys
import argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    NUSCENES_ROOT, NUSCENES_VERSION, CHECKPOINTS_DIR,
    BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS, DEVICE,
    DICE_LOSS_WEIGHT, FOCAL_LOSS_WEIGHT, IMAGE_SIZE
)
from src.dataset import NuScenesSAMDataset, collate_fn
from src.model import SAM2Wrapper, CombinedLoss, download_sam2_checkpoint


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: str,
    epoch: int,
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
    for batch in pbar:
        if batch is None:
            continue
        
        # Move to device
        images = batch["images"].to(device)
        boxes = batch["boxes"]
        point_coords = batch["point_coords"]
        point_labels = batch["point_labels"]
        mask_labels = batch["mask_labels"]
        
        # Move lists to device
        boxes = [b.to(device) for b in boxes]
        point_coords = [p.to(device) for p in point_coords]
        point_labels = [l.to(device) for l in point_labels]
        mask_labels = [m.to(device) for m in mask_labels]
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(
            images,
            point_coords=point_coords,
            point_labels=point_labels,
            boxes=boxes,
        )
        
        # Compute loss
        pred_masks = outputs["masks"]
        loss_dict = criterion(pred_masks, mask_labels)
        loss = loss_dict["loss"]
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "dice": f"{loss_dict['dice_loss'].item():.4f}",
        })
    
    return total_loss / max(num_batches, 1)


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> float:
    """Validate the model."""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            if batch is None:
                continue
            
            images = batch["images"].to(device)
            boxes = [b.to(device) for b in batch["boxes"]]
            point_coords = [p.to(device) for p in batch["point_coords"]]
            point_labels = [l.to(device) for l in batch["point_labels"]]
            mask_labels = [m.to(device) for m in batch["mask_labels"]]
            
            outputs = model(
                images,
                point_coords=point_coords,
                point_labels=point_labels,
                boxes=boxes,
            )
            
            loss_dict = criterion(outputs["masks"], mask_labels)
            total_loss += loss_dict["loss"].item()
            num_batches += 1
    
    return total_loss / max(num_batches, 1)


def main(args):
    """Main training function."""
    print("=" * 60)
    print("SAM2 Fine-tuning on NuScenes")
    print("=" * 60)
    
    # Device setup
    device = DEVICE if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Create datasets
    print("\nLoading datasets...")
    train_dataset = NuScenesSAMDataset(
        dataroot=str(NUSCENES_ROOT),
        version=NUSCENES_VERSION,
        split="train",
        cameras=["CAM_FRONT"],  # Start with front camera only
        image_size=IMAGE_SIZE,
        max_samples=args.max_samples,
    )
    
    val_dataset = NuScenesSAMDataset(
        dataroot=str(NUSCENES_ROOT),
        version=NUSCENES_VERSION,
        split="val",
        cameras=["CAM_FRONT"],
        image_size=IMAGE_SIZE,
        max_samples=args.max_samples // 4 if args.max_samples else None,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Windows compatibility
        collate_fn=collate_fn,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Download SAM2 checkpoint if needed
    checkpoint_path = None
    if args.download_checkpoint:
        print("\nDownloading SAM2 checkpoint...")
        checkpoint_path = download_sam2_checkpoint(
            model_type=args.model_type,
            save_dir=str(CHECKPOINTS_DIR)
        )
    
    # Create model
    print("\nInitializing model...")
    model = SAM2Wrapper(
        model_type=args.model_type,
        checkpoint_path=checkpoint_path,
        freeze_image_encoder=True,
        device=device,
    )
    model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer and criterion
    optimizer = optim.AdamW(
        model.get_trainable_params(),
        lr=args.lr,
        weight_decay=1e-4,
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6,
    )
    
    criterion = CombinedLoss(
        dice_weight=DICE_LOSS_WEIGHT,
        focal_weight=FOCAL_LOSS_WEIGHT,
    )
    
    # Training loop
    print("\nStarting training...")
    best_val_loss = float("inf")
    
    for epoch in range(args.epochs):
        # Train
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch
        )
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step()
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        print(f"  LR: {scheduler.get_last_lr()[0]:.2e}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = CHECKPOINTS_DIR / "best_model.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
            }, save_path)
            print(f"  ✓ Saved best model to {save_path}")
        
        # Save periodic checkpoint
        if (epoch + 1) % 5 == 0:
            save_path = CHECKPOINTS_DIR / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
            }, save_path)
    
    print("\nTraining complete!")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SAM2 on NuScenes")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--model_type", type=str, default="sam2_hiera_tiny", 
                        choices=["sam2_hiera_tiny", "sam2_hiera_small", "sam2_hiera_base_plus", "sam2_hiera_large"])
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of samples for testing")
    parser.add_argument("--download_checkpoint", action="store_true", help="Download SAM2 checkpoint")
    parser.add_argument("--debug", action="store_true", help="Run in debug mode with minimal data")
    
    args = parser.parse_args()
    
    if args.debug:
        args.epochs = 2
        args.max_samples = 20
        args.batch_size = 2
        print("Running in DEBUG mode")
    
    main(args)
