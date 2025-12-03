#!/usr/bin/env python
"""
Prepare dataset for training.

Usage:
    python prepare_data.py --dataset utkface --raw-dir data/raw --output-dir data/processed
    python prepare_data.py --dataset fairface --raw-dir data/raw/fairface --output-dir data/processed
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.dataset_builder import DatasetBuilder
from src.data.split_dataset import DatasetSplitter


def parse_args():
    parser = argparse.ArgumentParser(description='Prepare Dataset for Training')
    
    parser.add_argument('--dataset', type=str, default='utkface',
                        choices=['utkface', 'fairface'],
                        help='Dataset to process')
    parser.add_argument('--raw-dir', type=str, default='data/raw',
                        help='Directory containing raw dataset')
    parser.add_argument('--output-dir', type=str, default='data/processed',
                        help='Directory to save processed dataset')
    parser.add_argument('--splits-dir', type=str, default='data/splits',
                        help='Directory to save train/val/test splits')
    
    parser.add_argument('--target-size', type=int, nargs=2, default=[224, 224],
                        help='Target image size (height, width)')
    parser.add_argument('--detect-faces', action='store_true',
                        help='Detect and align faces using MTCNN')
    parser.add_argument('--min-face-size', type=int, default=50,
                        help='Minimum face size for detection')
    
    parser.add_argument('--train-ratio', type=float, default=0.7,
                        help='Training set ratio')
    parser.add_argument('--val-ratio', type=float, default=0.15,
                        help='Validation set ratio')
    parser.add_argument('--test-ratio', type=float, default=0.15,
                        help='Test set ratio')
    
    parser.add_argument('--download', action='store_true',
                        help='Download dataset (UTKFace only)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for splitting')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("\n" + "="*60)
    print("Dataset Preparation")
    print("="*60)
    print(f"\nDataset: {args.dataset}")
    print(f"Raw directory: {args.raw_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Target size: {args.target_size}")
    print("="*60 + "\n")
    
    # Create output directories
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    Path(args.splits_dir).mkdir(parents=True, exist_ok=True)
    
    # Download if requested
    if args.download and args.dataset == 'utkface':
        print("Downloading UTKFace dataset...")
        from src.data.dataset_builder import download_utkface
        download_utkface(args.raw_dir)
    
    # Build dataset
    print("Processing dataset...")
    builder = DatasetBuilder(
        raw_dir=args.raw_dir,
        processed_dir=args.output_dir,
        target_size=tuple(args.target_size),
        detect_faces=args.detect_faces,
        min_face_size=args.min_face_size
    )
    
    if args.dataset == 'utkface':
        metadata = builder.process_utkface()
    else:
        metadata = builder.process_fairface()
    
    print(f"\nProcessed {len(metadata)} images")
    
    # Create splits
    print("\nCreating train/val/test splits...")
    splitter = DatasetSplitter(
        metadata_path=f"{args.output_dir}/metadata.csv",
        output_dir=args.splits_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed
    )
    
    splits = splitter.create_stratified_split()
    
    print(f"\nSplit statistics:")
    print(f"  Training: {splits['train']} samples")
    print(f"  Validation: {splits['val']} samples")
    print(f"  Test: {splits['test']} samples")
    
    # Print age distribution
    print("\nAge distribution in training set:")
    train_ages = splitter.get_age_distribution('train')
    for bucket, count in train_ages.items():
        print(f"  {bucket}: {count} samples")
    
    print("\n" + "="*60)
    print("Dataset preparation complete!")
    print(f"Processed images: {args.output_dir}/images/")
    print(f"Metadata: {args.output_dir}/metadata.csv")
    print(f"Splits: {args.splits_dir}/")
    print("="*60)


if __name__ == '__main__':
    main()
