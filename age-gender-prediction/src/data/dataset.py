#!/usr/bin/env python3
"""
Dataset and DataLoader Module.

This module provides PyTorch Dataset and DataLoader classes
for the age-gender prediction task with support for:
- On-the-fly augmentations
- Balanced sampling / oversampling
- Multi-worker data loading
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Callable
import logging

import numpy as np
import pandas as pd
from PIL import Image
import cv2

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from .augmentation import get_train_transforms, get_val_transforms

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgeGenderDataset(Dataset):
    """
    PyTorch Dataset for age and gender prediction.
    
    Features:
    - Loads images from processed paths or original paths
    - Applies augmentations on-the-fly
    - Returns age (continuous) and gender (categorical) labels
    """
    
    def __init__(
        self,
        metadata: Union[str, Path, pd.DataFrame],
        image_dir: Optional[Union[str, Path]] = None,
        transform: Optional[Callable] = None,
        image_size: int = 224,
        use_processed: bool = True,
        cache_images: bool = False,
        return_metadata: bool = False
    ):
        """
        Initialize the dataset.
        
        Args:
            metadata: Path to metadata CSV or DataFrame
            image_dir: Base directory for images (if paths are relative)
            transform: Albumentations transform pipeline
            image_size: Target image size
            use_processed: Use processed (face-aligned) images
            cache_images: Cache images in memory (for small datasets)
            return_metadata: Also return metadata dict with each sample
        """
        # Load metadata
        if isinstance(metadata, (str, Path)):
            self.metadata = pd.read_csv(metadata)
        else:
            self.metadata = metadata.copy()
        
        self.image_dir = Path(image_dir) if image_dir else None
        self.transform = transform
        self.image_size = image_size
        self.use_processed = use_processed
        self.cache_images = cache_images
        self.return_metadata = return_metadata
        
        # Determine path column
        if use_processed and 'processed_path' in self.metadata.columns:
            self.path_column = 'processed_path'
        elif 'filepath' in self.metadata.columns:
            self.path_column = 'filepath'
        else:
            self.path_column = 'filename'
        
        # Validate data
        self._validate()
        
        # Image cache
        self.image_cache = {} if cache_images else None
        
        logger.info(f"Dataset initialized with {len(self)} samples")
    
    def _validate(self):
        """Validate dataset integrity."""
        # Check required columns
        required_cols = ['age', 'gender']
        for col in required_cols:
            if col not in self.metadata.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Validate age range
        invalid_ages = (self.metadata['age'] < 0) | (self.metadata['age'] > 120)
        if invalid_ages.sum() > 0:
            logger.warning(f"Found {invalid_ages.sum()} samples with invalid ages")
            self.metadata = self.metadata[~invalid_ages]
        
        # Validate gender values
        invalid_genders = ~self.metadata['gender'].isin([0, 1])
        if invalid_genders.sum() > 0:
            logger.warning(f"Found {invalid_genders.sum()} samples with invalid gender")
            self.metadata = self.metadata[~invalid_genders]
        
        # Reset index
        self.metadata = self.metadata.reset_index(drop=True)
    
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.metadata)
    
    def _load_image(self, path: Union[str, Path]) -> np.ndarray:
        """
        Load and preprocess image.
        
        Args:
            path: Image path
            
        Returns:
            Image as numpy array (RGB)
        """
        path = Path(path)
        
        # Handle relative paths
        if not path.is_absolute() and self.image_dir:
            path = self.image_dir / path
        
        try:
            # Load with PIL for better format support
            img = Image.open(path).convert('RGB')
            img = np.array(img)
            return img
            
        except Exception as e:
            logger.error(f"Error loading image {path}: {e}")
            # Return blank image on error
            return np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary with 'image', 'age', 'gender', and optionally 'metadata'
        """
        row = self.metadata.iloc[idx]
        
        # Get image path
        img_path = row[self.path_column]
        
        # Load image (from cache or disk)
        if self.cache_images and idx in self.image_cache:
            image = self.image_cache[idx].copy()
        else:
            image = self._load_image(img_path)
            if self.cache_images:
                self.image_cache[idx] = image.copy()
        
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        else:
            # Default: resize and convert to tensor
            image = cv2.resize(image, (self.image_size, self.image_size))
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Get labels
        age = torch.tensor(row['age'], dtype=torch.float32)
        gender = torch.tensor(row['gender'], dtype=torch.long)
        
        result = {
            'image': image,
            'age': age,
            'gender': gender
        }
        
        # Add metadata if requested
        if self.return_metadata:
            result['metadata'] = {
                'filename': row.get('filename', ''),
                'age_bucket': row.get('age_bucket', ''),
                'race': row.get('race', -1),
                'source': row.get('source', '')
            }
        
        return result
    
    def get_class_weights(self, column: str = 'age_bucket') -> torch.Tensor:
        """
        Calculate class weights for balanced sampling.
        
        Args:
            column: Column to use for balancing
            
        Returns:
            Tensor of sample weights
        """
        if column not in self.metadata.columns:
            column = 'gender'
        
        # Count class frequencies
        class_counts = self.metadata[column].value_counts()
        
        # Calculate weights (inverse frequency)
        total = len(self.metadata)
        weights = []
        
        for idx, row in self.metadata.iterrows():
            class_val = row[column]
            count = class_counts[class_val]
            weight = total / (len(class_counts) * count)
            weights.append(weight)
        
        return torch.tensor(weights, dtype=torch.float32)
    
    def get_age_distribution(self) -> Dict:
        """Get age distribution statistics."""
        return {
            'mean': self.metadata['age'].mean(),
            'std': self.metadata['age'].std(),
            'min': self.metadata['age'].min(),
            'max': self.metadata['age'].max(),
            'median': self.metadata['age'].median()
        }
    
    def get_gender_distribution(self) -> Dict:
        """Get gender distribution."""
        counts = self.metadata['gender'].value_counts().to_dict()
        total = len(self.metadata)
        return {
            'male': counts.get(0, 0),
            'female': counts.get(1, 0),
            'male_pct': counts.get(0, 0) / total * 100,
            'female_pct': counts.get(1, 0) / total * 100
        }


def create_dataloaders(
    data_dir: Union[str, Path],
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    use_balanced_sampling: bool = True,
    balance_column: str = 'age_bucket',
    pin_memory: bool = True,
    prefetch_factor: int = 2
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        data_dir: Base data directory
        batch_size: Batch size
        num_workers: Number of data loading workers
        image_size: Target image size
        use_balanced_sampling: Use weighted random sampling for train
        balance_column: Column to use for balancing
        pin_memory: Pin memory for faster GPU transfer
        prefetch_factor: Number of batches to prefetch
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    data_dir = Path(data_dir)
    processed_dir = data_dir / 'processed'
    
    # Get transforms
    train_transform = get_train_transforms(image_size=image_size)
    val_transform = get_val_transforms(image_size=image_size)
    
    # Create datasets
    train_metadata = processed_dir / 'train' / 'metadata.csv'
    val_metadata = processed_dir / 'val' / 'metadata.csv'
    test_metadata = processed_dir / 'test' / 'metadata.csv'
    
    # Check if split files exist, otherwise use main metadata
    if not train_metadata.exists():
        logger.warning("Split files not found. Using main metadata.")
        main_metadata = pd.read_csv(processed_dir / 'metadata.csv')
        
        # Random split
        from sklearn.model_selection import train_test_split
        train_df, temp_df = train_test_split(main_metadata, test_size=0.3, random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
    else:
        train_df = pd.read_csv(train_metadata)
        val_df = pd.read_csv(val_metadata)
        test_df = pd.read_csv(test_metadata)
    
    # Create datasets
    train_dataset = AgeGenderDataset(
        metadata=train_df,
        transform=train_transform,
        image_size=image_size
    )
    
    val_dataset = AgeGenderDataset(
        metadata=val_df,
        transform=val_transform,
        image_size=image_size
    )
    
    test_dataset = AgeGenderDataset(
        metadata=test_df,
        transform=val_transform,
        image_size=image_size
    )
    
    # Create samplers
    if use_balanced_sampling:
        train_weights = train_dataset.get_class_weights(balance_column)
        train_sampler = WeightedRandomSampler(
            weights=train_weights,
            num_samples=len(train_dataset),
            replacement=True
        )
        shuffle = False
    else:
        train_sampler = None
        shuffle = True
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor if num_workers > 0 else None
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor if num_workers > 0 else None
    )
    
    logger.info(f"Created dataloaders - Train: {len(train_loader)}, Val: {len(val_loader)}, Test: {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader


def create_single_loader(
    metadata: Union[str, Path, pd.DataFrame],
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    is_training: bool = True,
    use_balanced_sampling: bool = False
) -> DataLoader:
    """
    Create a single dataloader.
    
    Args:
        metadata: Metadata CSV path or DataFrame
        batch_size: Batch size
        num_workers: Number of workers
        image_size: Target image size
        is_training: Whether this is for training
        use_balanced_sampling: Use balanced sampling
        
    Returns:
        DataLoader instance
    """
    transform = get_train_transforms(image_size) if is_training else get_val_transforms(image_size)
    
    dataset = AgeGenderDataset(
        metadata=metadata,
        transform=transform,
        image_size=image_size
    )
    
    sampler = None
    shuffle = is_training
    
    if use_balanced_sampling and is_training:
        weights = dataset.get_class_weights()
        sampler = WeightedRandomSampler(weights, len(dataset), replacement=True)
        shuffle = False
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=is_training
    )


if __name__ == "__main__":
    # Test dataloader
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size
    )
    
    # Test loading a batch
    batch = next(iter(train_loader))
    print(f"Batch keys: {batch.keys()}")
    print(f"Image shape: {batch['image'].shape}")
    print(f"Age shape: {batch['age'].shape}")
    print(f"Gender shape: {batch['gender'].shape}")
    print(f"Age range: {batch['age'].min():.1f} - {batch['age'].max():.1f}")
    print(f"Gender distribution: {batch['gender'].sum()}/{len(batch['gender'])}")
