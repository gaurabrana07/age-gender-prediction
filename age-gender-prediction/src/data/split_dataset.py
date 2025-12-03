#!/usr/bin/env python3
"""
Dataset Splitting Module.

This module handles stratified splitting of the dataset
into train, validation, and test sets while maintaining
balanced distributions across age buckets and gender.
"""

import os
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import logging

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatasetSplitter:
    """
    Stratified dataset splitter for age-gender data.
    
    Ensures balanced distribution of age buckets and gender
    across train, validation, and test sets.
    """
    
    def __init__(
        self,
        data_dir: Union[str, Path],
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_state: int = 42
    ):
        """
        Initialize the splitter.
        
        Args:
            data_dir: Base data directory
            train_ratio: Proportion for training set
            val_ratio: Proportion for validation set
            test_ratio: Proportion for test set
            random_state: Random seed for reproducibility
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"
        
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / 'processed'
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_state = random_state
    
    def create_stratification_key(self, df: pd.DataFrame) -> pd.Series:
        """
        Create a stratification key combining age bucket and gender.
        
        Args:
            df: DataFrame with age_bucket and gender columns
            
        Returns:
            Series with stratification keys
        """
        return df['age_bucket'].astype(str) + '_' + df['gender'].astype(str)
    
    def split(
        self,
        metadata: pd.DataFrame,
        stratify_by: str = 'combined'
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split dataset into train, validation, and test sets.
        
        Args:
            metadata: DataFrame with image metadata
            stratify_by: Column to stratify by ('age_bucket', 'gender', 'combined')
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info(f"Splitting {len(metadata)} samples...")
        
        # Create stratification column
        if stratify_by == 'combined':
            strat_col = self.create_stratification_key(metadata)
        elif stratify_by in metadata.columns:
            strat_col = metadata[stratify_by]
        else:
            strat_col = None
            logger.warning(f"Stratification column '{stratify_by}' not found. Using random split.")
        
        # Handle small strata (need at least 2 samples per stratum)
        if strat_col is not None:
            strat_counts = strat_col.value_counts()
            small_strata = strat_counts[strat_counts < 2].index
            
            if len(small_strata) > 0:
                logger.warning(f"Found {len(small_strata)} strata with < 2 samples. Merging.")
                # Map small strata to 'other'
                strat_col = strat_col.apply(
                    lambda x: 'other' if x in small_strata else x
                )
        
        # First split: train vs (val + test)
        val_test_ratio = self.val_ratio + self.test_ratio
        
        try:
            train_df, temp_df = train_test_split(
                metadata,
                test_size=val_test_ratio,
                stratify=strat_col,
                random_state=self.random_state
            )
        except ValueError as e:
            logger.warning(f"Stratified split failed: {e}. Using random split.")
            train_df, temp_df = train_test_split(
                metadata,
                test_size=val_test_ratio,
                random_state=self.random_state
            )
        
        # Second split: val vs test
        relative_test_ratio = self.test_ratio / val_test_ratio
        
        # Update stratification for remaining data
        if strat_col is not None:
            temp_strat = self.create_stratification_key(temp_df)
            strat_counts = temp_strat.value_counts()
            small_strata = strat_counts[strat_counts < 2].index
            temp_strat = temp_strat.apply(
                lambda x: 'other' if x in small_strata else x
            )
        else:
            temp_strat = None
        
        try:
            val_df, test_df = train_test_split(
                temp_df,
                test_size=relative_test_ratio,
                stratify=temp_strat,
                random_state=self.random_state
            )
        except ValueError:
            val_df, test_df = train_test_split(
                temp_df,
                test_size=relative_test_ratio,
                random_state=self.random_state
            )
        
        logger.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def save_splits(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        copy_images: bool = False
    ):
        """
        Save split datasets to separate directories and CSV files.
        
        Args:
            train_df: Training set metadata
            val_df: Validation set metadata
            test_df: Test set metadata
            copy_images: Whether to copy images to split directories
        """
        splits = {
            'train': train_df,
            'val': val_df,
            'test': test_df
        }
        
        for split_name, df in splits.items():
            split_dir = self.processed_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            
            # Save metadata
            csv_path = split_dir / 'metadata.csv'
            df.to_csv(csv_path, index=False)
            logger.info(f"Saved {split_name} metadata: {csv_path}")
            
            # Copy images if requested
            if copy_images and 'processed_path' in df.columns:
                images_dir = split_dir / 'images'
                images_dir.mkdir(exist_ok=True)
                
                for idx, row in df.iterrows():
                    src = Path(row['processed_path'])
                    if src.exists():
                        dst = images_dir / src.name
                        shutil.copy(src, dst)
        
        # Save split statistics
        stats = {
            'train_size': len(train_df),
            'val_size': len(val_df),
            'test_size': len(test_df),
            'train_ratio': self.train_ratio,
            'val_ratio': self.val_ratio,
            'test_ratio': self.test_ratio,
            'random_state': self.random_state
        }
        
        stats_path = self.processed_dir / 'split_stats.json'
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        logger.info(f"Saved split statistics: {stats_path}")
    
    def print_distribution(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame
    ):
        """Print distribution statistics for each split."""
        splits = {'Train': train_df, 'Val': val_df, 'Test': test_df}
        
        print("\n" + "=" * 60)
        print("DATASET DISTRIBUTION")
        print("=" * 60)
        
        for name, df in splits.items():
            print(f"\n{name} Set ({len(df)} samples)")
            print("-" * 40)
            
            # Gender distribution
            print("\nGender Distribution:")
            gender_counts = df['gender'].value_counts()
            for g, count in gender_counts.items():
                gender_name = 'Male' if g == 0 else 'Female'
                pct = count / len(df) * 100
                print(f"  {gender_name}: {count} ({pct:.1f}%)")
            
            # Age bucket distribution
            print("\nAge Bucket Distribution:")
            if 'age_bucket' in df.columns:
                bucket_counts = df['age_bucket'].value_counts().sort_index()
                for bucket, count in bucket_counts.items():
                    pct = count / len(df) * 100
                    print(f"  {bucket}: {count} ({pct:.1f}%)")
            
            # Age statistics
            print("\nAge Statistics:")
            print(f"  Mean: {df['age'].mean():.1f}")
            print(f"  Std: {df['age'].std():.1f}")
            print(f"  Min: {df['age'].min()}")
            print(f"  Max: {df['age'].max()}")


def split_dataset(
    data_dir: str = "data",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    copy_images: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Main function to split the dataset.
    
    Args:
        data_dir: Base data directory
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        copy_images: Whether to copy images to split directories
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    # Initialize splitter
    splitter = DatasetSplitter(
        data_dir=data_dir,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio
    )
    
    # Load metadata
    metadata_path = splitter.processed_dir / 'metadata.csv'
    
    if not metadata_path.exists():
        logger.error(f"Metadata not found: {metadata_path}")
        logger.info("Run dataset_builder.py first to create metadata.")
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")
    
    metadata = pd.read_csv(metadata_path)
    logger.info(f"Loaded {len(metadata)} samples from metadata")
    
    # Split dataset
    train_df, val_df, test_df = splitter.split(metadata)
    
    # Save splits
    splitter.save_splits(train_df, val_df, test_df, copy_images=copy_images)
    
    # Print distribution
    splitter.print_distribution(train_df, val_df, test_df)
    
    return train_df, val_df, test_df


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Split dataset into train/val/test")
    parser.add_argument("--data-dir", type=str, default="data",
                        help="Data directory")
    parser.add_argument("--train-ratio", type=float, default=0.7,
                        help="Training set ratio")
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="Validation set ratio")
    parser.add_argument("--test-ratio", type=float, default=0.15,
                        help="Test set ratio")
    parser.add_argument("--copy-images", action="store_true",
                        help="Copy images to split directories")
    
    args = parser.parse_args()
    
    split_dataset(
        data_dir=args.data_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        copy_images=args.copy_images
    )


if __name__ == "__main__":
    main()
