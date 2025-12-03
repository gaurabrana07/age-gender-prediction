#!/usr/bin/env python3
"""
Grad-CAM Implementation.

This module provides Gradient-weighted Class Activation Mapping (Grad-CAM)
for visualizing what the model focuses on for age and gender predictions.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import cv2


class GradCAM:
    """
    Grad-CAM: Visual Explanations from Deep Networks.
    
    Generates heatmaps showing which regions of the input image
    are most important for the model's predictions.
    """
    
    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
        use_cuda: bool = True
    ):
        """
        Initialize Grad-CAM.
        
        Args:
            model: The model to explain
            target_layer: Layer to compute CAM from (default: last conv layer)
            use_cuda: Whether to use GPU
        """
        self.model = model
        self.model.eval()
        self.use_cuda = use_cuda and torch.cuda.is_available()
        
        if self.use_cuda:
            self.model = self.model.cuda()
        
        # Find target layer if not specified
        if target_layer is None:
            self.target_layer = self._find_target_layer()
        else:
            self.target_layer = target_layer
        
        # Storage for gradients and activations
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _find_target_layer(self) -> nn.Module:
        """Find the last convolutional layer in the backbone."""
        # For EfficientNet, the last conv layer is in the backbone
        target = None
        
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                target = module
        
        if target is None:
            raise ValueError("Could not find a convolutional layer in the model")
        
        return target
    
    def _register_hooks(self):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def _get_cam_weights(self, grads: torch.Tensor) -> torch.Tensor:
        """
        Compute CAM weights from gradients.
        
        Args:
            grads: Gradients tensor [B, C, H, W]
            
        Returns:
            Weights tensor [B, C]
        """
        # Global average pooling of gradients
        return torch.mean(grads, dim=(2, 3))
    
    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target: str = 'age',
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Input image tensor [B, C, H, W]
            target: Target output ('age' or 'gender')
            target_class: For gender, which class to visualize (0=male, 1=female)
            
        Returns:
            CAM heatmap as numpy array [H, W]
        """
        if self.use_cuda:
            input_tensor = input_tensor.cuda()
        
        input_tensor.requires_grad_(True)
        
        # Forward pass
        outputs = self.model(input_tensor)
        
        # Get target output for backprop
        if target == 'age':
            target_output = outputs['age']
            if len(target_output.shape) == 0:
                target_output = target_output.unsqueeze(0)
            score = target_output.sum()
        else:  # gender
            if target_class is None:
                # Use predicted class
                target_class = outputs['gender'].argmax(dim=1)
            
            if isinstance(target_class, int):
                target_class = torch.tensor([target_class])
            
            if self.use_cuda:
                target_class = target_class.cuda()
            
            score = outputs['gender'].gather(1, target_class.unsqueeze(1)).sum()
        
        # Backward pass
        self.model.zero_grad()
        score.backward(retain_graph=True)
        
        # Get weights and activations
        weights = self._get_cam_weights(self.gradients)  # [B, C]
        activations = self.activations  # [B, C, H, W]
        
        # Compute weighted sum
        cam = torch.sum(weights.unsqueeze(-1).unsqueeze(-1) * activations, dim=1)
        
        # ReLU to keep only positive contributions
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        # Convert to numpy and resize
        cam = cam.squeeze().cpu().numpy()
        
        return cam
    
    def generate_heatmap(
        self,
        cam: np.ndarray,
        image: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Overlay CAM heatmap on original image.
        
        Args:
            cam: CAM array [H, W]
            image: Original image [H, W, C]
            alpha: Overlay transparency
            
        Returns:
            Visualization image
        """
        # Resize CAM to image size
        h, w = image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Convert to heatmap
        heatmap = cv2.applyColorMap(
            np.uint8(255 * cam_resized),
            cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay
        if image.max() <= 1.0:
            image = np.uint8(255 * image)
        
        result = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        
        return result
    
    def __call__(
        self,
        input_tensor: torch.Tensor,
        target: str = 'age',
        target_class: Optional[int] = None,
        return_heatmap: bool = True,
        original_image: Optional[np.ndarray] = None
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Generate Grad-CAM visualization.
        
        Args:
            input_tensor: Input tensor [B, C, H, W]
            target: Target output ('age' or 'gender')
            target_class: For gender, which class to visualize
            return_heatmap: Whether to return overlaid heatmap
            original_image: Original image for overlay
            
        Returns:
            CAM array or (CAM, heatmap) if return_heatmap=True
        """
        cam = self.generate_cam(input_tensor, target, target_class)
        
        if return_heatmap and original_image is not None:
            heatmap = self.generate_heatmap(cam, original_image)
            return cam, heatmap
        
        return cam


class GradCAMPlusPlus(GradCAM):
    """
    Grad-CAM++: Improved Visual Explanations.
    
    Enhanced version of Grad-CAM that produces better visualizations
    for multiple instances of the same class.
    """
    
    def _get_cam_weights(self, grads: torch.Tensor) -> torch.Tensor:
        """
        Compute Grad-CAM++ weights.
        
        Args:
            grads: Gradients tensor [B, C, H, W]
            
        Returns:
            Weights tensor [B, C]
        """
        # Grad-CAM++ uses second and third derivatives
        grads_power_2 = grads ** 2
        grads_power_3 = grads ** 3
        
        # Sum over spatial dimensions
        sum_activations = torch.sum(self.activations, dim=(2, 3), keepdim=True)
        
        # Compute alpha coefficients
        alpha_num = grads_power_2
        alpha_denom = 2 * grads_power_2 + sum_activations * grads_power_3 + 1e-8
        alpha = alpha_num / alpha_denom
        
        # Compute weights
        weights = torch.sum(alpha * F.relu(grads), dim=(2, 3))
        
        return weights


class ScoreCAM(GradCAM):
    """
    Score-CAM: Score-Weighted Visual Explanations.
    
    Gradient-free alternative to Grad-CAM that uses
    forward passes to compute importance weights.
    """
    
    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target: str = 'age',
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate Score-CAM heatmap.
        
        Args:
            input_tensor: Input image tensor [B, C, H, W]
            target: Target output ('age' or 'gender')
            target_class: For gender, which class to visualize
            
        Returns:
            CAM heatmap as numpy array
        """
        if self.use_cuda:
            input_tensor = input_tensor.cuda()
        
        # Get activations through forward pass
        with torch.no_grad():
            outputs = self.model(input_tensor)
            activations = self.activations
        
        b, c, h, w = activations.shape
        _, _, H, W = input_tensor.shape
        
        # Upsample activations to input size
        upsampled = F.interpolate(
            activations,
            size=(H, W),
            mode='bilinear',
            align_corners=False
        )
        
        # Normalize each activation map
        upsampled = upsampled - upsampled.min()
        upsampled = upsampled / (upsampled.max() + 1e-8)
        
        scores = []
        
        # Compute score for each activation map
        with torch.no_grad():
            for i in range(c):
                # Mask input with activation map
                masked_input = input_tensor * upsampled[:, i:i+1, :, :]
                
                # Forward pass
                masked_outputs = self.model(masked_input)
                
                # Get target score
                if target == 'age':
                    score = masked_outputs['age'].mean()
                else:
                    if target_class is None:
                        target_class = outputs['gender'].argmax(dim=1).item()
                    score = F.softmax(masked_outputs['gender'], dim=1)[0, target_class]
                
                scores.append(score.item())
        
        # Compute weighted sum
        scores = torch.tensor(scores).to(activations.device)
        scores = F.softmax(scores, dim=0)
        
        cam = torch.sum(scores.view(1, -1, 1, 1) * activations, dim=1)
        
        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.squeeze().cpu().numpy()


def visualize_gradcam(
    model: nn.Module,
    image: np.ndarray,
    transform,
    device: str = 'cuda',
    target: str = 'both'
) -> Dict[str, np.ndarray]:
    """
    Generate Grad-CAM visualizations for age and gender.
    
    Args:
        model: The model
        image: Input image (numpy array, RGB)
        transform: Preprocessing transform
        device: Device to use
        target: 'age', 'gender', or 'both'
        
    Returns:
        Dictionary with 'age_cam', 'gender_cam', 'age_heatmap', 'gender_heatmap'
    """
    # Preprocess image
    input_tensor = transform(image=image)['image']
    input_tensor = input_tensor.unsqueeze(0)
    
    # Create Grad-CAM object
    gradcam = GradCAM(model, use_cuda=(device == 'cuda'))
    
    results = {}
    
    if target in ['age', 'both']:
        cam, heatmap = gradcam(
            input_tensor,
            target='age',
            return_heatmap=True,
            original_image=image
        )
        results['age_cam'] = cam
        results['age_heatmap'] = heatmap
    
    if target in ['gender', 'both']:
        cam, heatmap = gradcam(
            input_tensor,
            target='gender',
            return_heatmap=True,
            original_image=image
        )
        results['gender_cam'] = cam
        results['gender_heatmap'] = heatmap
    
    return results


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    
    from src.models.model import create_model
    from src.data.augmentation import get_val_transforms
    
    # Create model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = create_model(backbone='efficientnet_b0', device=device)
    
    # Create dummy image
    dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Get transforms
    transform = get_val_transforms(image_size=224)
    
    # Generate visualizations
    results = visualize_gradcam(
        model=model,
        image=dummy_image,
        transform=transform,
        device=device
    )
    
    print("Generated visualizations:")
    for key, value in results.items():
        print(f"  {key}: shape={value.shape}")
