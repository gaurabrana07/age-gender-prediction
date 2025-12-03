#!/usr/bin/env python3
"""
Loss Functions Module.

This module implements loss functions for the multi-task
age and gender prediction model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class MAELoss(nn.Module):
    """
    Mean Absolute Error loss for age regression.
    
    More robust to outliers than MSE.
    """
    
    def __init__(self, reduction: str = 'mean'):
        """
        Initialize MAE loss.
        
        Args:
            reduction: Reduction mode ('mean', 'sum', 'none')
        """
        super().__init__()
        self.reduction = reduction
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute MAE loss.
        
        Args:
            predictions: Predicted ages [B]
            targets: Target ages [B]
            
        Returns:
            MAE loss value
        """
        loss = torch.abs(predictions - targets)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class HuberLoss(nn.Module):
    """
    Huber loss (Smooth L1) for age regression.
    
    Combines MSE for small errors and MAE for large errors.
    """
    
    def __init__(self, delta: float = 1.0, reduction: str = 'mean'):
        """
        Initialize Huber loss.
        
        Args:
            delta: Threshold for switching between L1 and L2
            reduction: Reduction mode
        """
        super().__init__()
        self.delta = delta
        self.reduction = reduction
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Huber loss.
        
        Args:
            predictions: Predicted ages
            targets: Target ages
            
        Returns:
            Huber loss value
        """
        diff = torch.abs(predictions - targets)
        
        # Quadratic for small errors, linear for large
        loss = torch.where(
            diff < self.delta,
            0.5 * diff ** 2,
            self.delta * (diff - 0.5 * self.delta)
        )
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross entropy with label smoothing for gender classification.
    
    Helps prevent overconfidence and improves generalization.
    """
    
    def __init__(self, smoothing: float = 0.1, reduction: str = 'mean'):
        """
        Initialize label smoothing cross entropy.
        
        Args:
            smoothing: Label smoothing factor (0 = no smoothing)
            reduction: Reduction mode
        """
        super().__init__()
        self.smoothing = smoothing
        self.reduction = reduction
        self.confidence = 1.0 - smoothing
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute label smoothing cross entropy loss.
        
        Args:
            predictions: Logits [B, C]
            targets: Class indices [B]
            
        Returns:
            Loss value
        """
        num_classes = predictions.size(-1)
        
        # Create smoothed labels
        with torch.no_grad():
            smooth_labels = torch.zeros_like(predictions)
            smooth_labels.fill_(self.smoothing / (num_classes - 1))
            smooth_labels.scatter_(1, targets.unsqueeze(1), self.confidence)
        
        # Compute cross entropy
        log_probs = F.log_softmax(predictions, dim=-1)
        loss = -(smooth_labels * log_probs).sum(dim=-1)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance in gender classification.
    
    Down-weights well-classified examples and focuses on hard examples.
    """
    
    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        """
        Initialize focal loss.
        
        Args:
            alpha: Class weights [C]
            gamma: Focusing parameter (higher = more focus on hard examples)
            reduction: Reduction mode
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            predictions: Logits [B, C]
            targets: Class indices [B]
            
        Returns:
            Focal loss value
        """
        probs = F.softmax(predictions, dim=-1)
        ce_loss = F.cross_entropy(predictions, targets, reduction='none')
        
        # Get probability for target class
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        # Focal weight
        focal_weight = (1 - p_t) ** self.gamma
        
        # Apply alpha weighting if provided
        if self.alpha is not None:
            alpha = self.alpha.to(predictions.device)
            alpha_t = alpha.gather(0, targets)
            focal_weight = focal_weight * alpha_t
        
        loss = focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class AgeGenderLoss(nn.Module):
    """
    Combined loss for multi-task age and gender prediction.
    
    Combines age regression loss and gender classification loss
    with configurable weighting.
    """
    
    def __init__(
        self,
        age_loss: str = 'mae',
        gender_loss: str = 'cross_entropy',
        age_weight: float = 1.0,
        gender_weight: float = 1.0,
        label_smoothing: float = 0.1,
        focal_gamma: float = 2.0,
        age_huber_delta: float = 5.0
    ):
        """
        Initialize combined loss.
        
        Args:
            age_loss: Age loss type ('mae', 'mse', 'huber')
            gender_loss: Gender loss type ('cross_entropy', 'focal', 'label_smoothing')
            age_weight: Weight for age loss
            gender_weight: Weight for gender loss
            label_smoothing: Label smoothing factor
            focal_gamma: Focal loss gamma
            age_huber_delta: Huber loss delta
        """
        super().__init__()
        
        self.age_weight = age_weight
        self.gender_weight = gender_weight
        
        # Age loss
        if age_loss == 'mae':
            self.age_criterion = MAELoss()
        elif age_loss == 'mse':
            self.age_criterion = nn.MSELoss()
        elif age_loss == 'huber':
            self.age_criterion = HuberLoss(delta=age_huber_delta)
        else:
            raise ValueError(f"Unknown age loss: {age_loss}")
        
        # Gender loss
        if gender_loss == 'cross_entropy':
            self.gender_criterion = nn.CrossEntropyLoss()
        elif gender_loss == 'focal':
            self.gender_criterion = FocalLoss(gamma=focal_gamma)
        elif gender_loss == 'label_smoothing':
            self.gender_criterion = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
        else:
            raise ValueError(f"Unknown gender loss: {gender_loss}")
    
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            predictions: Dict with 'age' and 'gender' predictions
            targets: Dict with 'age' and 'gender' targets
            
        Returns:
            Dict with 'total', 'age', and 'gender' losses
        """
        # Age loss
        age_loss = self.age_criterion(predictions['age'], targets['age'])
        
        # Gender loss
        gender_loss = self.gender_criterion(predictions['gender'], targets['gender'])
        
        # Combined loss
        total_loss = self.age_weight * age_loss + self.gender_weight * gender_loss
        
        return {
            'total': total_loss,
            'age': age_loss,
            'gender': gender_loss
        }


class AdaptiveWeightedLoss(nn.Module):
    """
    Adaptive loss weighting using uncertainty.
    
    Learns optimal task weights during training based on
    homoscedastic uncertainty (Kendall et al., 2018).
    """
    
    def __init__(
        self,
        age_loss: str = 'mae',
        gender_loss: str = 'cross_entropy'
    ):
        """
        Initialize adaptive weighted loss.
        
        Args:
            age_loss: Age loss type
            gender_loss: Gender loss type
        """
        super().__init__()
        
        # Learnable log variances (uncertainty)
        self.log_var_age = nn.Parameter(torch.zeros(1))
        self.log_var_gender = nn.Parameter(torch.zeros(1))
        
        # Base losses
        if age_loss == 'mae':
            self.age_criterion = MAELoss()
        else:
            self.age_criterion = nn.MSELoss()
        
        if gender_loss == 'cross_entropy':
            self.gender_criterion = nn.CrossEntropyLoss()
        else:
            self.gender_criterion = LabelSmoothingCrossEntropy()
    
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Compute adaptive weighted loss.
        
        Args:
            predictions: Dict with predictions
            targets: Dict with targets
            
        Returns:
            Dict with losses
        """
        # Base losses
        age_loss = self.age_criterion(predictions['age'], targets['age'])
        gender_loss = self.gender_criterion(predictions['gender'], targets['gender'])
        
        # Adaptive weighting using uncertainty
        # L = 1/(2*var) * L_task + log(var)
        precision_age = torch.exp(-self.log_var_age)
        precision_gender = torch.exp(-self.log_var_gender)
        
        weighted_age_loss = precision_age * age_loss + self.log_var_age
        weighted_gender_loss = precision_gender * gender_loss + self.log_var_gender
        
        total_loss = weighted_age_loss + weighted_gender_loss
        
        return {
            'total': total_loss,
            'age': age_loss,
            'gender': gender_loss,
            'age_weight': precision_age.detach(),
            'gender_weight': precision_gender.detach()
        }


def get_loss_function(
    loss_type: str = 'standard',
    age_loss: str = 'mae',
    gender_loss: str = 'cross_entropy',
    age_weight: float = 1.0,
    gender_weight: float = 1.0,
    **kwargs
) -> nn.Module:
    """
    Factory function to create loss function.
    
    Args:
        loss_type: Type of loss ('standard', 'adaptive')
        age_loss: Age loss type
        gender_loss: Gender loss type
        age_weight: Age loss weight
        gender_weight: Gender loss weight
        **kwargs: Additional arguments
        
    Returns:
        Loss module
    """
    if loss_type == 'standard':
        return AgeGenderLoss(
            age_loss=age_loss,
            gender_loss=gender_loss,
            age_weight=age_weight,
            gender_weight=gender_weight,
            **kwargs
        )
    elif loss_type == 'adaptive':
        return AdaptiveWeightedLoss(
            age_loss=age_loss,
            gender_loss=gender_loss
        )
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == "__main__":
    # Test losses
    batch_size = 16
    
    # Dummy predictions
    predictions = {
        'age': torch.randn(batch_size) * 20 + 30,
        'gender': torch.randn(batch_size, 2)
    }
    
    # Dummy targets
    targets = {
        'age': torch.randint(1, 80, (batch_size,)).float(),
        'gender': torch.randint(0, 2, (batch_size,))
    }
    
    # Test standard loss
    print("Testing Standard Loss:")
    loss_fn = get_loss_function('standard')
    losses = loss_fn(predictions, targets)
    print(f"  Total: {losses['total'].item():.4f}")
    print(f"  Age: {losses['age'].item():.4f}")
    print(f"  Gender: {losses['gender'].item():.4f}")
    
    # Test adaptive loss
    print("\nTesting Adaptive Loss:")
    loss_fn = get_loss_function('adaptive')
    losses = loss_fn(predictions, targets)
    print(f"  Total: {losses['total'].item():.4f}")
    print(f"  Age: {losses['age'].item():.4f}")
    print(f"  Gender: {losses['gender'].item():.4f}")
    print(f"  Age weight: {losses['age_weight'].item():.4f}")
    print(f"  Gender weight: {losses['gender_weight'].item():.4f}")
