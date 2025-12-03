#!/usr/bin/env python3
"""
Augmentation Pipeline Module.

This module provides comprehensive data augmentation using Albumentations
for training robust age and gender prediction models.
"""

import cv2
import numpy as np
from typing import Dict, Tuple, Optional, Callable
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(
    image_size: int = 224,
    p_horizontal_flip: float = 0.5,
    p_rotation: float = 0.3,
    rotation_limit: int = 15,
    p_color_jitter: float = 0.4,
    brightness_limit: float = 0.2,
    contrast_limit: float = 0.2,
    saturation_limit: float = 0.2,
    hue_limit: float = 0.1,
    p_noise: float = 0.3,
    noise_var_limit: Tuple[float, float] = (10.0, 50.0),
    p_blur: float = 0.2,
    blur_limit: int = 5,
    p_cutout: float = 0.3,
    cutout_size: float = 0.2,
    num_holes: int = 1,
    p_shift_scale_rotate: float = 0.3,
    shift_limit: float = 0.1,
    scale_limit: float = 0.15,
    normalize: bool = True,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> A.Compose:
    """
    Create training augmentation pipeline.
    
    This pipeline includes:
    - Resize to target size
    - Horizontal flip
    - Rotation
    - Color jitter (brightness, contrast, saturation, hue)
    - Gaussian noise
    - Gaussian blur
    - Cutout / CoarseDropout
    - Shift, scale, rotate
    - Normalization
    
    Args:
        image_size: Target image size
        p_horizontal_flip: Probability of horizontal flip
        p_rotation: Probability of rotation
        rotation_limit: Maximum rotation angle
        p_color_jitter: Probability of color jitter
        brightness_limit: Brightness adjustment range
        contrast_limit: Contrast adjustment range
        saturation_limit: Saturation adjustment range
        hue_limit: Hue adjustment range
        p_noise: Probability of Gaussian noise
        noise_var_limit: Noise variance range
        p_blur: Probability of Gaussian blur
        blur_limit: Maximum blur kernel size
        p_cutout: Probability of cutout
        cutout_size: Size of cutout relative to image
        num_holes: Number of cutout holes
        p_shift_scale_rotate: Probability of shift/scale/rotate
        shift_limit: Maximum shift proportion
        scale_limit: Maximum scale change
        normalize: Whether to normalize
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Albumentations Compose transform
    """
    transforms = [
        # Resize
        A.Resize(height=image_size, width=image_size),
        
        # Spatial transforms
        A.HorizontalFlip(p=p_horizontal_flip),
        
        A.ShiftScaleRotate(
            shift_limit=shift_limit,
            scale_limit=scale_limit,
            rotate_limit=rotation_limit,
            border_mode=cv2.BORDER_REFLECT_101,
            p=p_shift_scale_rotate
        ),
        
        # Rotation (additional)
        A.Rotate(
            limit=rotation_limit,
            border_mode=cv2.BORDER_REFLECT_101,
            p=p_rotation
        ),
        
        # Color transforms
        A.OneOf([
            A.ColorJitter(
                brightness=brightness_limit,
                contrast=contrast_limit,
                saturation=saturation_limit,
                hue=hue_limit,
                p=1.0
            ),
            A.RandomBrightnessContrast(
                brightness_limit=brightness_limit,
                contrast_limit=contrast_limit,
                p=1.0
            ),
            A.HueSaturationValue(
                hue_shift_limit=int(hue_limit * 180),
                sat_shift_limit=int(saturation_limit * 255),
                val_shift_limit=int(brightness_limit * 255),
                p=1.0
            ),
        ], p=p_color_jitter),
        
        # Noise and blur
        A.OneOf([
            A.GaussNoise(var_limit=noise_var_limit, p=1.0),
            A.ISONoise(
                color_shift=(0.01, 0.05),
                intensity=(0.1, 0.5),
                p=1.0
            ),
        ], p=p_noise),
        
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, blur_limit), p=1.0),
            A.MotionBlur(blur_limit=(3, blur_limit), p=1.0),
        ], p=p_blur),
        
        # Cutout / occlusion
        A.CoarseDropout(
            max_holes=num_holes,
            max_height=int(image_size * cutout_size),
            max_width=int(image_size * cutout_size),
            min_holes=1,
            min_height=int(image_size * cutout_size * 0.5),
            min_width=int(image_size * cutout_size * 0.5),
            fill_value=0,
            p=p_cutout
        ),
        
        # Additional augmentations for robustness
        A.OneOf([
            A.CLAHE(clip_limit=2.0, p=1.0),
            A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=1.0),
            A.Emboss(alpha=(0.2, 0.5), strength=(0.2, 0.7), p=1.0),
        ], p=0.2),
        
        # Image quality variations
        A.OneOf([
            A.ImageCompression(quality_lower=60, quality_upper=100, p=1.0),
            A.Downscale(scale_min=0.5, scale_max=0.9, p=1.0),
        ], p=0.2),
    ]
    
    # Add normalization
    if normalize:
        transforms.extend([
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ])
    else:
        transforms.append(ToTensorV2())
    
    return A.Compose(transforms)


def get_val_transforms(
    image_size: int = 224,
    normalize: bool = True,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> A.Compose:
    """
    Create validation/test augmentation pipeline.
    
    Only includes resize and normalization for consistent evaluation.
    
    Args:
        image_size: Target image size
        normalize: Whether to normalize
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Albumentations Compose transform
    """
    transforms = [
        A.Resize(height=image_size, width=image_size),
    ]
    
    if normalize:
        transforms.extend([
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ])
    else:
        transforms.append(ToTensorV2())
    
    return A.Compose(transforms)


def get_inference_transforms(
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> A.Compose:
    """
    Create inference augmentation pipeline.
    
    Same as validation but explicitly named for clarity.
    
    Args:
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Albumentations Compose transform
    """
    return get_val_transforms(
        image_size=image_size,
        normalize=True,
        mean=mean,
        std=std
    )


def get_tta_transforms(
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> list:
    """
    Get Test-Time Augmentation transforms.
    
    Returns a list of transforms to apply for TTA.
    Predictions are averaged across all augmented versions.
    
    Args:
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        List of Albumentations transforms
    """
    base_transform = [
        A.Resize(height=image_size, width=image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2()
    ]
    
    tta_transforms = [
        # Original
        A.Compose(base_transform),
        
        # Horizontal flip
        A.Compose([
            A.Resize(height=image_size, width=image_size),
            A.HorizontalFlip(p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ]),
        
        # Slight rotation left
        A.Compose([
            A.Resize(height=image_size, width=image_size),
            A.Rotate(limit=(5, 5), border_mode=cv2.BORDER_REFLECT_101, p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ]),
        
        # Slight rotation right
        A.Compose([
            A.Resize(height=image_size, width=image_size),
            A.Rotate(limit=(-5, -5), border_mode=cv2.BORDER_REFLECT_101, p=1.0),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ]),
        
        # Slight scale up
        A.Compose([
            A.Resize(height=int(image_size * 1.1), width=int(image_size * 1.1)),
            A.CenterCrop(height=image_size, width=image_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2()
        ]),
    ]
    
    return tta_transforms


class CutoutAugmentation:
    """
    Custom cutout augmentation that can be applied to tensor images.
    """
    
    def __init__(
        self,
        n_holes: int = 1,
        length: int = 32,
        p: float = 0.5
    ):
        """
        Initialize cutout.
        
        Args:
            n_holes: Number of holes to cut out
            length: Length of each hole
            p: Probability of applying cutout
        """
        self.n_holes = n_holes
        self.length = length
        self.p = p
    
    def __call__(self, img: np.ndarray) -> np.ndarray:
        """Apply cutout to image."""
        if np.random.random() > self.p:
            return img
        
        h, w = img.shape[:2]
        mask = np.ones((h, w), np.float32)
        
        for _ in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)
            
            y1 = max(0, y - self.length // 2)
            y2 = min(h, y + self.length // 2)
            x1 = max(0, x - self.length // 2)
            x2 = min(w, x + self.length // 2)
            
            mask[y1:y2, x1:x2] = 0.0
        
        mask = mask[:, :, np.newaxis]
        img = img * mask
        
        return img


class MixupAugmentation:
    """
    Mixup augmentation for batch-level mixing.
    """
    
    def __init__(self, alpha: float = 0.2, p: float = 0.5):
        """
        Initialize mixup.
        
        Args:
            alpha: Mixup interpolation coefficient
            p: Probability of applying mixup
        """
        self.alpha = alpha
        self.p = p
    
    def __call__(
        self,
        images,
        age_labels,
        gender_labels
    ):
        """
        Apply mixup to a batch.
        
        Args:
            images: Batch of images [B, C, H, W]
            age_labels: Age labels [B]
            gender_labels: Gender labels [B]
            
        Returns:
            Mixed images and labels
        """
        import torch
        
        if np.random.random() > self.p:
            return images, age_labels, gender_labels, torch.ones(images.size(0))
        
        batch_size = images.size(0)
        
        # Sample lambda from beta distribution
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Random permutation
        index = torch.randperm(batch_size).to(images.device)
        
        # Mix images
        mixed_images = lam * images + (1 - lam) * images[index]
        
        # Mix labels
        mixed_age = lam * age_labels + (1 - lam) * age_labels[index]
        
        # For gender (discrete), we'll return both labels with weights
        lam_tensor = torch.full((batch_size,), lam, device=images.device)
        
        return mixed_images, mixed_age, (gender_labels, gender_labels[index]), lam_tensor


def denormalize(
    tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
):
    """
    Denormalize a tensor image.
    
    Args:
        tensor: Normalized tensor [C, H, W]
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Denormalized tensor
    """
    import torch
    
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    
    if tensor.device != mean.device:
        mean = mean.to(tensor.device)
        std = std.to(tensor.device)
    
    return tensor * std + mean


if __name__ == "__main__":
    # Test augmentations
    import matplotlib.pyplot as plt
    
    # Create sample image
    sample_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    # Test train transforms
    train_transform = get_train_transforms(image_size=224)
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for i in range(8):
        augmented = train_transform(image=sample_image)['image']
        # Convert tensor to numpy for display
        img = augmented.permute(1, 2, 0).numpy()
        img = denormalize(augmented).permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        axes[i].imshow(img)
        axes[i].set_title(f'Augmentation {i+1}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('augmentation_samples.png')
    print("Saved augmentation samples to augmentation_samples.png")
