#!/usr/bin/env python3
"""
Multi-Task Age & Gender Prediction Model.

This module implements a multi-task CNN architecture using
EfficientNet backbone with separate heads for age regression
and gender classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class AttentionPooling(nn.Module):
    """
    Attention-based global pooling layer.
    
    Learns to weight different spatial locations
    for more discriminative feature aggregation.
    """
    
    def __init__(self, in_features: int, hidden_dim: int = 256):
        """
        Initialize attention pooling.
        
        Args:
            in_features: Number of input features
            hidden_dim: Hidden dimension for attention
        """
        super().__init__()
        
        self.attention = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply attention pooling.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            Pooled features [B, C]
        """
        b, c, h, w = x.shape
        
        # Reshape to [B, H*W, C]
        x_flat = x.view(b, c, -1).permute(0, 2, 1)
        
        # Compute attention weights
        attn_weights = self.attention(x_flat)  # [B, H*W, 1]
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # Apply attention
        pooled = (x_flat * attn_weights).sum(dim=1)  # [B, C]
        
        return pooled


class AgeHead(nn.Module):
    """
    Age regression head.
    
    Predicts a single continuous value for age.
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_dims: List[int] = [512, 256],
        dropout: float = 0.3,
        activation: str = 'relu'
    ):
        """
        Initialize age head.
        
        Args:
            in_features: Number of input features
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout rate
            activation: Activation function
        """
        super().__init__()
        
        layers = []
        prev_dim = in_features
        
        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.BatchNorm1d(dim),
                nn.ReLU(inplace=True) if activation == 'relu' else nn.GELU(),
                nn.Dropout(dropout)
            ])
            prev_dim = dim
        
        layers.append(nn.Linear(prev_dim, 1))
        
        self.head = nn.Sequential(*layers)
        
        # Initialize final layer
        nn.init.xavier_normal_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input features [B, in_features]
            
        Returns:
            Age predictions [B, 1]
        """
        return self.head(x)


class GenderHead(nn.Module):
    """
    Gender classification head.
    
    Predicts binary gender (male/female).
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_dims: List[int] = [256],
        num_classes: int = 2,
        dropout: float = 0.3
    ):
        """
        Initialize gender head.
        
        Args:
            in_features: Number of input features
            hidden_dims: List of hidden layer dimensions
            num_classes: Number of output classes
            dropout: Dropout rate
        """
        super().__init__()
        
        layers = []
        prev_dim = in_features
        
        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.BatchNorm1d(dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
            prev_dim = dim
        
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.head = nn.Sequential(*layers)
        
        # Initialize final layer
        nn.init.xavier_normal_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input features [B, in_features]
            
        Returns:
            Gender logits [B, num_classes]
        """
        return self.head(x)


class AgeGenderModel(nn.Module):
    """
    Multi-task model for age and gender prediction.
    
    Architecture:
    - Backbone: EfficientNet (configurable)
    - Pooling: Global Average Pooling or Attention Pooling
    - Shared features layer
    - Age regression head
    - Gender classification head
    """
    
    def __init__(
        self,
        backbone: str = 'efficientnet_b0',
        pretrained: bool = True,
        num_gender_classes: int = 2,
        dropout: float = 0.3,
        use_attention_pooling: bool = False,
        freeze_backbone: bool = False,
        freeze_layers: int = 0
    ):
        """
        Initialize the model.
        
        Args:
            backbone: Backbone architecture name
            pretrained: Use pretrained weights
            num_gender_classes: Number of gender classes
            dropout: Dropout rate
            use_attention_pooling: Use attention pooling instead of GAP
            freeze_backbone: Freeze all backbone weights
            freeze_layers: Number of backbone layers to freeze
        """
        super().__init__()
        
        self.backbone_name = backbone
        self.use_attention_pooling = use_attention_pooling
        
        # Create backbone
        if TIMM_AVAILABLE:
            self.backbone = timm.create_model(
                backbone,
                pretrained=pretrained,
                num_classes=0,  # Remove classifier
                global_pool='' if use_attention_pooling else 'avg'
            )
            self.num_features = self.backbone.num_features
        else:
            # Fallback to torchvision
            from torchvision import models
            if 'efficientnet' in backbone.lower():
                base_model = models.efficientnet_b0(
                    weights='IMAGENET1K_V1' if pretrained else None
                )
                self.num_features = base_model.classifier[1].in_features
                self.backbone = nn.Sequential(*list(base_model.children())[:-1])
                if not use_attention_pooling:
                    self.backbone = nn.Sequential(
                        self.backbone,
                        nn.AdaptiveAvgPool2d(1),
                        nn.Flatten()
                    )
            else:
                raise ValueError(f"Unsupported backbone without timm: {backbone}")
        
        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        elif freeze_layers > 0:
            self._freeze_layers(freeze_layers)
        
        # Attention pooling
        if use_attention_pooling:
            self.attention_pool = AttentionPooling(self.num_features)
        
        # Shared feature layer
        self.shared_fc = nn.Sequential(
            nn.Linear(self.num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # Task-specific heads
        self.age_head = AgeHead(
            in_features=512,
            hidden_dims=[256, 128],
            dropout=dropout
        )
        
        self.gender_head = GenderHead(
            in_features=512,
            hidden_dims=[128],
            num_classes=num_gender_classes,
            dropout=dropout
        )
        
        # Feature maps for Grad-CAM
        self.feature_maps = None
        self.gradients = None
    
    def _freeze_layers(self, num_layers: int):
        """Freeze first N layers of backbone."""
        children = list(self.backbone.children())
        for i, child in enumerate(children[:num_layers]):
            for param in child.parameters():
                param.requires_grad = False
    
    def _save_gradient(self, grad):
        """Hook for saving gradients."""
        self.gradients = grad
    
    def get_feature_maps(self) -> Optional[torch.Tensor]:
        """Get stored feature maps for visualization."""
        return self.feature_maps
    
    def get_gradients(self) -> Optional[torch.Tensor]:
        """Get stored gradients for Grad-CAM."""
        return self.gradients
    
    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input images [B, C, H, W]
            return_features: Also return intermediate features
            
        Returns:
            Dictionary with 'age', 'gender' predictions
        """
        # Extract backbone features
        features = self.backbone(x)
        
        # Store feature maps for Grad-CAM
        if len(features.shape) == 4:  # [B, C, H, W]
            self.feature_maps = features
            if features.requires_grad:
                features.register_hook(self._save_gradient)
        
        # Apply pooling if needed
        if self.use_attention_pooling and len(features.shape) == 4:
            features = self.attention_pool(features)
        elif len(features.shape) == 4:
            features = F.adaptive_avg_pool2d(features, 1).flatten(1)
        
        # Shared features
        shared = self.shared_fc(features)
        
        # Task-specific outputs
        age_pred = self.age_head(shared)
        gender_logits = self.gender_head(shared)
        
        output = {
            'age': age_pred.squeeze(-1),  # [B]
            'gender': gender_logits,  # [B, 2]
            'gender_prob': F.softmax(gender_logits, dim=-1)  # [B, 2]
        }
        
        if return_features:
            output['features'] = features
            output['shared_features'] = shared
        
        return output
    
    def predict(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Inference-friendly prediction.
        
        Args:
            x: Input images [B, C, H, W]
            
        Returns:
            Tuple of (age_predictions, gender_predictions, gender_confidence)
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
            
            age = output['age']
            gender_prob = output['gender_prob']
            gender = torch.argmax(gender_prob, dim=-1)
            confidence = gender_prob.max(dim=-1)[0]
            
        return age, gender, confidence
    
    def get_model_size(self) -> Dict:
        """Get model size information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # Calculate size in MB
        param_size = sum(p.numel() * p.element_size() for p in self.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in self.buffers())
        total_size_mb = (param_size + buffer_size) / 1024 / 1024
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'frozen_params': total_params - trainable_params,
            'size_mb': total_size_mb
        }


def create_model(
    backbone: str = 'efficientnet_b0',
    pretrained: bool = True,
    dropout: float = 0.3,
    freeze_backbone: bool = False,
    device: Optional[str] = None
) -> AgeGenderModel:
    """
    Factory function to create model.
    
    Args:
        backbone: Backbone architecture
        pretrained: Use pretrained weights
        dropout: Dropout rate
        freeze_backbone: Freeze backbone weights
        device: Device to place model on
        
    Returns:
        Initialized model
    """
    model = AgeGenderModel(
        backbone=backbone,
        pretrained=pretrained,
        dropout=dropout,
        freeze_backbone=freeze_backbone
    )
    
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = model.to(device)
    
    # Print model info
    info = model.get_model_size()
    print(f"Model created: {backbone}")
    print(f"  Total params: {info['total_params']:,}")
    print(f"  Trainable params: {info['trainable_params']:,}")
    print(f"  Size: {info['size_mb']:.2f} MB")
    print(f"  Device: {device}")
    
    return model


class EnsembleModel(nn.Module):
    """
    Ensemble of multiple age-gender models.
    
    Combines predictions from multiple models for better accuracy.
    """
    
    def __init__(self, models: List[AgeGenderModel]):
        """
        Initialize ensemble.
        
        Args:
            models: List of trained models
        """
        super().__init__()
        self.models = nn.ModuleList(models)
        self.num_models = len(models)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through all models and average.
        
        Args:
            x: Input images
            
        Returns:
            Averaged predictions
        """
        all_ages = []
        all_gender_probs = []
        
        for model in self.models:
            output = model(x)
            all_ages.append(output['age'])
            all_gender_probs.append(output['gender_prob'])
        
        # Average predictions
        avg_age = torch.stack(all_ages).mean(dim=0)
        avg_gender_prob = torch.stack(all_gender_probs).mean(dim=0)
        
        return {
            'age': avg_age,
            'gender': torch.argmax(avg_gender_prob, dim=-1),
            'gender_prob': avg_gender_prob,
            'age_std': torch.stack(all_ages).std(dim=0),  # Uncertainty estimate
        }


if __name__ == "__main__":
    # Test model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create model
    model = create_model(
        backbone='efficientnet_b0',
        pretrained=True,
        device=device
    )
    
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 3, 224, 224).to(device)
    
    model.eval()
    with torch.no_grad():
        output = model(x)
    
    print(f"\nTest forward pass:")
    print(f"  Input shape: {x.shape}")
    print(f"  Age output shape: {output['age'].shape}")
    print(f"  Gender output shape: {output['gender'].shape}")
    print(f"  Age predictions: {output['age'].cpu().numpy()}")
    print(f"  Gender predictions: {output['gender'].argmax(dim=1).cpu().numpy()}")
