#!/usr/bin/env python
"""
Main training script for Age-Gender Prediction System.

Usage:
    python train_model.py --config config.json
    python train_model.py --epochs 50 --batch-size 32 --lr 1e-4
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from src.models.model import AgeGenderModel
from src.data.dataset import create_dataloaders
from src.train.train import Trainer
from src.utils.helpers import seed_everything, get_device


def parse_args():
    parser = argparse.ArgumentParser(description='Train Age-Gender Prediction Model')
    
    # Data arguments
    parser.add_argument('--train-csv', type=str, default='data/splits/train.csv',
                        help='Path to training CSV')
    parser.add_argument('--val-csv', type=str, default='data/splits/val.csv',
                        help='Path to validation CSV')
    parser.add_argument('--image-dir', type=str, default='data/processed/images',
                        help='Path to image directory')
    
    # Model arguments
    parser.add_argument('--backbone', type=str, default='efficientnet_b0',
                        help='Model backbone (efficientnet_b0, resnet34, etc.)')
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help='Use pretrained backbone')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['cosine', 'plateau', 'step'],
                        help='Learning rate scheduler')
    parser.add_argument('--use-amp', action='store_true', default=True,
                        help='Use mixed precision training')
    parser.add_argument('--gradient-clip', type=float, default=1.0,
                        help='Gradient clipping value')
    
    # Loss arguments
    parser.add_argument('--age-weight', type=float, default=1.0,
                        help='Weight for age loss')
    parser.add_argument('--gender-weight', type=float, default=1.0,
                        help='Weight for gender loss')
    
    # Other arguments
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to JSON config file (overrides other args)')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Load config file if provided
    if args.config:
        with open(args.config, 'r') as f:
            config = json.load(f)
        # Override args with config values
        for section in config.values():
            if isinstance(section, dict):
                for key, value in section.items():
                    key = key.replace('_', '-')
                    if hasattr(args, key.replace('-', '_')):
                        setattr(args, key.replace('-', '_'), value)
    
    # Set random seed
    seed_everything(args.seed)
    
    # Get device
    device = get_device()
    
    print("\n" + "="*60)
    print("Age-Gender Prediction Model Training")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Backbone: {args.backbone}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.lr}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Mixed Precision: {args.use_amp}")
    print(f"  Device: {device}")
    print("="*60 + "\n")
    
    # Create model
    print("Creating model...")
    model = AgeGenderModel(
        backbone=args.backbone,
        pretrained=args.pretrained,
        dropout=args.dropout
    )
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}\n")
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader, _ = create_dataloaders(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        test_csv=args.val_csv,  # Use val as test for training script
        image_dir=args.image_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augment=True
    )
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}\n")
    
    # Create trainer config
    trainer_config = {
        'learning_rate': args.lr,
        'epochs': args.epochs,
        'weight_decay': args.weight_decay,
        'scheduler': args.scheduler,
        'use_amp': args.use_amp,
        'gradient_clip': args.gradient_clip,
        'age_weight': args.age_weight,
        'gender_weight': args.gender_weight,
        'checkpoint_dir': args.checkpoint_dir,
        'device': device,
    }
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=trainer_config
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Train
    print("\nStarting training...\n")
    trainer.train()
    
    print("\n" + "="*60)
    print("Training completed!")
    print(f"Best model saved to: {args.checkpoint_dir}/best_model.pth")
    print("="*60)


if __name__ == '__main__':
    main()
