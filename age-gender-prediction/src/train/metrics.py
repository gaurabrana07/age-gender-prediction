#!/usr/bin/env python3
"""
Metrics Module.

This module implements evaluation metrics for age and gender prediction.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


class MetricsCalculator:
    """
    Calculate and track metrics for age and gender prediction.
    """
    
    def __init__(self):
        """Initialize metrics calculator."""
        self.reset()
    
    def reset(self):
        """Reset all accumulated metrics."""
        self.age_predictions = []
        self.age_targets = []
        self.gender_predictions = []
        self.gender_targets = []
        self.age_buckets = []
        self.races = []
    
    def update(
        self,
        age_pred: torch.Tensor,
        age_target: torch.Tensor,
        gender_pred: torch.Tensor,
        gender_target: torch.Tensor,
        age_bucket: Optional[List[str]] = None,
        race: Optional[List[int]] = None
    ):
        """
        Update metrics with batch predictions.
        
        Args:
            age_pred: Predicted ages [B]
            age_target: Target ages [B]
            gender_pred: Predicted gender logits [B, 2] or labels [B]
            gender_target: Target gender labels [B]
            age_bucket: Optional age bucket labels
            race: Optional race labels
        """
        # Convert to numpy
        if isinstance(age_pred, torch.Tensor):
            age_pred = age_pred.detach().cpu().numpy()
        if isinstance(age_target, torch.Tensor):
            age_target = age_target.detach().cpu().numpy()
        if isinstance(gender_pred, torch.Tensor):
            if len(gender_pred.shape) > 1:
                gender_pred = gender_pred.argmax(dim=1)
            gender_pred = gender_pred.detach().cpu().numpy()
        if isinstance(gender_target, torch.Tensor):
            gender_target = gender_target.detach().cpu().numpy()
        
        self.age_predictions.extend(age_pred.flatten())
        self.age_targets.extend(age_target.flatten())
        self.gender_predictions.extend(gender_pred.flatten())
        self.gender_targets.extend(gender_target.flatten())
        
        if age_bucket is not None:
            self.age_buckets.extend(age_bucket)
        if race is not None:
            self.races.extend(race)
    
    def compute_age_metrics(self) -> Dict[str, float]:
        """
        Compute age regression metrics.
        
        Returns:
            Dictionary of age metrics
        """
        predictions = np.array(self.age_predictions)
        targets = np.array(self.age_targets)
        
        # Mean Absolute Error
        mae = np.mean(np.abs(predictions - targets))
        
        # Root Mean Squared Error
        rmse = np.sqrt(np.mean((predictions - targets) ** 2))
        
        # Mean Error (bias)
        me = np.mean(predictions - targets)
        
        # Cumulative Score (CS) at different thresholds
        errors = np.abs(predictions - targets)
        cs_5 = np.mean(errors <= 5) * 100  # % within 5 years
        cs_10 = np.mean(errors <= 10) * 100  # % within 10 years
        
        # Correlation
        correlation = np.corrcoef(predictions, targets)[0, 1] if len(predictions) > 1 else 0.0
        
        return {
            'age_mae': mae,
            'age_rmse': rmse,
            'age_me': me,
            'age_cs@5': cs_5,
            'age_cs@10': cs_10,
            'age_correlation': correlation
        }
    
    def compute_gender_metrics(self) -> Dict[str, float]:
        """
        Compute gender classification metrics.
        
        Returns:
            Dictionary of gender metrics
        """
        predictions = np.array(self.gender_predictions)
        targets = np.array(self.gender_targets)
        
        # Accuracy
        accuracy = accuracy_score(targets, predictions) * 100
        
        # Precision, Recall, F1
        precision = precision_score(targets, predictions, average='weighted', zero_division=0) * 100
        recall = recall_score(targets, predictions, average='weighted', zero_division=0) * 100
        f1 = f1_score(targets, predictions, average='weighted', zero_division=0) * 100
        
        # Per-class metrics
        precision_per_class = precision_score(targets, predictions, average=None, zero_division=0) * 100
        recall_per_class = recall_score(targets, predictions, average=None, zero_division=0) * 100
        
        return {
            'gender_accuracy': accuracy,
            'gender_precision': precision,
            'gender_recall': recall,
            'gender_f1': f1,
            'gender_precision_male': precision_per_class[0] if len(precision_per_class) > 0 else 0,
            'gender_precision_female': precision_per_class[1] if len(precision_per_class) > 1 else 0,
            'gender_recall_male': recall_per_class[0] if len(recall_per_class) > 0 else 0,
            'gender_recall_female': recall_per_class[1] if len(recall_per_class) > 1 else 0,
        }
    
    def compute_confusion_matrix(self) -> np.ndarray:
        """
        Compute gender confusion matrix.
        
        Returns:
            2x2 confusion matrix
        """
        predictions = np.array(self.gender_predictions)
        targets = np.array(self.gender_targets)
        
        return confusion_matrix(targets, predictions, labels=[0, 1])
    
    def compute_age_bucket_metrics(self) -> Dict[str, Dict[str, float]]:
        """
        Compute MAE per age bucket.
        
        Returns:
            Dictionary mapping bucket name to metrics
        """
        if not self.age_buckets:
            return {}
        
        predictions = np.array(self.age_predictions)
        targets = np.array(self.age_targets)
        buckets = np.array(self.age_buckets)
        
        bucket_metrics = {}
        
        for bucket in np.unique(buckets):
            mask = buckets == bucket
            if mask.sum() > 0:
                bucket_preds = predictions[mask]
                bucket_targets = targets[mask]
                
                mae = np.mean(np.abs(bucket_preds - bucket_targets))
                count = mask.sum()
                
                bucket_metrics[bucket] = {
                    'mae': mae,
                    'count': int(count),
                    'mean_age': np.mean(bucket_targets)
                }
        
        return bucket_metrics
    
    def compute_fairness_metrics(self) -> Dict[str, Dict[str, float]]:
        """
        Compute fairness metrics across demographic groups.
        
        Returns:
            Dictionary with fairness metrics per race
        """
        if not self.races:
            return {}
        
        race_names = {0: 'white', 1: 'black', 2: 'asian', 3: 'indian', 4: 'other'}
        
        predictions = np.array(self.age_predictions)
        targets = np.array(self.age_targets)
        gender_preds = np.array(self.gender_predictions)
        gender_targets = np.array(self.gender_targets)
        races = np.array(self.races)
        
        fairness_metrics = {}
        
        for race_id, race_name in race_names.items():
            mask = races == race_id
            if mask.sum() > 0:
                # Age MAE
                race_age_preds = predictions[mask]
                race_age_targets = targets[mask]
                age_mae = np.mean(np.abs(race_age_preds - race_age_targets))
                
                # Gender accuracy
                race_gender_preds = gender_preds[mask]
                race_gender_targets = gender_targets[mask]
                gender_acc = accuracy_score(race_gender_targets, race_gender_preds) * 100
                
                fairness_metrics[race_name] = {
                    'age_mae': age_mae,
                    'gender_accuracy': gender_acc,
                    'count': int(mask.sum())
                }
        
        # Compute disparity metrics
        if fairness_metrics:
            age_maes = [m['age_mae'] for m in fairness_metrics.values()]
            gender_accs = [m['gender_accuracy'] for m in fairness_metrics.values()]
            
            fairness_metrics['_disparity'] = {
                'age_mae_max_diff': max(age_maes) - min(age_maes),
                'gender_acc_max_diff': max(gender_accs) - min(gender_accs),
                'age_mae_std': np.std(age_maes),
                'gender_acc_std': np.std(gender_accs)
            }
        
        return fairness_metrics
    
    def compute_all(self) -> Dict[str, any]:
        """
        Compute all metrics.
        
        Returns:
            Dictionary with all metrics
        """
        metrics = {}
        
        # Age metrics
        metrics.update(self.compute_age_metrics())
        
        # Gender metrics
        metrics.update(self.compute_gender_metrics())
        
        # Confusion matrix
        metrics['gender_confusion_matrix'] = self.compute_confusion_matrix()
        
        # Age bucket metrics
        metrics['age_bucket_metrics'] = self.compute_age_bucket_metrics()
        
        # Fairness metrics
        metrics['fairness_metrics'] = self.compute_fairness_metrics()
        
        return metrics
    
    def get_summary(self) -> str:
        """
        Get a formatted summary of metrics.
        
        Returns:
            Formatted string summary
        """
        metrics = self.compute_all()
        
        lines = [
            "=" * 50,
            "EVALUATION METRICS SUMMARY",
            "=" * 50,
            "",
            "Age Regression:",
            f"  MAE: {metrics['age_mae']:.2f} years",
            f"  RMSE: {metrics['age_rmse']:.2f} years",
            f"  CS@5: {metrics['age_cs@5']:.1f}%",
            f"  CS@10: {metrics['age_cs@10']:.1f}%",
            f"  Correlation: {metrics['age_correlation']:.3f}",
            "",
            "Gender Classification:",
            f"  Accuracy: {metrics['gender_accuracy']:.2f}%",
            f"  Precision: {metrics['gender_precision']:.2f}%",
            f"  Recall: {metrics['gender_recall']:.2f}%",
            f"  F1 Score: {metrics['gender_f1']:.2f}%",
            "",
            "Confusion Matrix:",
            f"  {metrics['gender_confusion_matrix']}",
            ""
        ]
        
        # Age bucket metrics
        if metrics['age_bucket_metrics']:
            lines.append("Age Bucket MAE:")
            for bucket, bucket_metrics in sorted(metrics['age_bucket_metrics'].items()):
                lines.append(f"  {bucket}: {bucket_metrics['mae']:.2f} (n={bucket_metrics['count']})")
            lines.append("")
        
        # Fairness metrics
        if metrics['fairness_metrics']:
            lines.append("Fairness Metrics (by Race):")
            for race, race_metrics in metrics['fairness_metrics'].items():
                if race != '_disparity':
                    lines.append(f"  {race}: MAE={race_metrics['age_mae']:.2f}, Acc={race_metrics['gender_accuracy']:.1f}%")
            if '_disparity' in metrics['fairness_metrics']:
                disp = metrics['fairness_metrics']['_disparity']
                lines.append(f"  Max Age MAE Diff: {disp['age_mae_max_diff']:.2f}")
                lines.append(f"  Max Gender Acc Diff: {disp['gender_acc_max_diff']:.1f}%")
        
        lines.append("=" * 50)
        
        return "\n".join(lines)


class EarlyStopping:
    """
    Early stopping handler.
    
    Stops training when validation metric stops improving.
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'min',
        restore_best: bool = True
    ):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait
            min_delta: Minimum improvement required
            mode: 'min' for loss, 'max' for accuracy
            restore_best: Whether to restore best weights
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best = restore_best
        
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.best_weights = None
        self.counter = 0
        self.early_stop = False
    
    def __call__(self, value: float, model: torch.nn.Module) -> bool:
        """
        Check if should stop training.
        
        Args:
            value: Current metric value
            model: Model to potentially save weights from
            
        Returns:
            True if should stop
        """
        if self.mode == 'min':
            improved = value < self.best_value - self.min_delta
        else:
            improved = value > self.best_value + self.min_delta
        
        if improved:
            self.best_value = value
            self.counter = 0
            if self.restore_best:
                self.best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop
    
    def restore(self, model: torch.nn.Module):
        """Restore best weights to model."""
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)


class AverageMeter:
    """
    Computes and stores the average and current value.
    """
    
    def __init__(self, name: str = ""):
        self.name = name
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"


if __name__ == "__main__":
    # Test metrics
    np.random.seed(42)
    
    # Create sample data
    n_samples = 500
    age_targets = np.random.randint(1, 80, n_samples)
    age_preds = age_targets + np.random.randn(n_samples) * 5
    gender_targets = np.random.randint(0, 2, n_samples)
    gender_preds = gender_targets.copy()
    gender_preds[np.random.rand(n_samples) < 0.1] = 1 - gender_preds[np.random.rand(n_samples) < 0.1]
    
    # Calculate metrics
    calc = MetricsCalculator()
    calc.update(
        torch.tensor(age_preds),
        torch.tensor(age_targets),
        torch.tensor(gender_preds),
        torch.tensor(gender_targets)
    )
    
    print(calc.get_summary())
