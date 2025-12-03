#!/usr/bin/env python3
"""
Evaluation Module.

This module implements comprehensive model evaluation including
per-bucket analysis, fairness metrics, and detailed reports.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Optional, List, Any
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.model import AgeGenderModel, create_model
from src.data.dataset import create_dataloaders, AgeGenderDataset
from src.data.augmentation import get_val_transforms
from src.train.metrics import MetricsCalculator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Evaluator:
    """
    Comprehensive model evaluator.
    
    Provides detailed evaluation including:
    - Per-age-bucket MAE
    - Gender confusion matrix
    - Fairness analysis by demographics
    - Prediction distribution analysis
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda',
        use_tta: bool = False
    ):
        """
        Initialize evaluator.
        
        Args:
            model: Model to evaluate
            device: Device to run on
            use_tta: Use test-time augmentation
        """
        self.model = model.to(device)
        self.device = device
        self.use_tta = use_tta
        self.metrics_calc = MetricsCalculator()
    
    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        return_predictions: bool = False
    ) -> Dict[str, Any]:
        """
        Evaluate model on dataset.
        
        Args:
            dataloader: DataLoader to evaluate on
            return_predictions: Also return raw predictions
            
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        self.metrics_calc.reset()
        
        all_predictions = {
            'age_pred': [],
            'age_true': [],
            'gender_pred': [],
            'gender_true': [],
            'gender_prob': [],
            'age_bucket': [],
            'race': []
        }
        
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch['image'].to(self.device)
            age_targets = batch['age']
            gender_targets = batch['gender']
            
            # Forward pass
            outputs = self.model(images)
            
            # Get predictions
            age_pred = outputs['age'].cpu()
            gender_logits = outputs['gender'].cpu()
            gender_pred = gender_logits.argmax(dim=1)
            gender_prob = torch.softmax(gender_logits, dim=1)
            
            # Update metrics
            age_bucket = batch.get('metadata', {}).get('age_bucket', [])
            race = batch.get('metadata', {}).get('race', [])
            
            self.metrics_calc.update(
                age_pred, age_targets,
                gender_pred, gender_targets,
                age_bucket if age_bucket else None,
                race if race else None
            )
            
            # Store predictions
            if return_predictions:
                all_predictions['age_pred'].extend(age_pred.numpy().tolist())
                all_predictions['age_true'].extend(age_targets.numpy().tolist())
                all_predictions['gender_pred'].extend(gender_pred.numpy().tolist())
                all_predictions['gender_true'].extend(gender_targets.numpy().tolist())
                all_predictions['gender_prob'].extend(gender_prob.numpy().tolist())
        
        # Compute all metrics
        metrics = self.metrics_calc.compute_all()
        
        if return_predictions:
            metrics['predictions'] = all_predictions
        
        return metrics
    
    def evaluate_by_age_bucket(
        self,
        dataloader: DataLoader
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate MAE per age bucket.
        
        Args:
            dataloader: DataLoader to evaluate
            
        Returns:
            Dictionary with metrics per age bucket
        """
        self.model.eval()
        
        bucket_predictions = {}
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating by age bucket"):
                images = batch['image'].to(self.device)
                age_targets = batch['age'].numpy()
                
                outputs = self.model(images)
                age_pred = outputs['age'].cpu().numpy()
                
                # Assign to buckets based on true age
                for pred, true_age in zip(age_pred, age_targets):
                    bucket = self._get_age_bucket(true_age)
                    
                    if bucket not in bucket_predictions:
                        bucket_predictions[bucket] = {'pred': [], 'true': []}
                    
                    bucket_predictions[bucket]['pred'].append(pred)
                    bucket_predictions[bucket]['true'].append(true_age)
        
        # Compute metrics per bucket
        bucket_metrics = {}
        for bucket, data in bucket_predictions.items():
            pred = np.array(data['pred'])
            true = np.array(data['true'])
            
            mae = np.mean(np.abs(pred - true))
            rmse = np.sqrt(np.mean((pred - true) ** 2))
            bias = np.mean(pred - true)
            
            bucket_metrics[bucket] = {
                'mae': float(mae),
                'rmse': float(rmse),
                'bias': float(bias),
                'count': len(pred),
                'mean_true_age': float(np.mean(true))
            }
        
        return bucket_metrics
    
    def _get_age_bucket(self, age: float) -> str:
        """Get age bucket label."""
        age = int(age)
        if age <= 5:
            return '0-5'
        elif age <= 12:
            return '6-12'
        elif age <= 19:
            return '13-19'
        elif age <= 30:
            return '20-30'
        elif age <= 45:
            return '31-45'
        elif age <= 60:
            return '46-60'
        elif age <= 80:
            return '61-80'
        else:
            return '81+'
    
    def generate_report(
        self,
        dataloader: DataLoader,
        output_path: Optional[str] = None
    ) -> str:
        """
        Generate comprehensive evaluation report.
        
        Args:
            dataloader: DataLoader to evaluate
            output_path: Optional path to save report
            
        Returns:
            Formatted report string
        """
        # Run evaluation
        metrics = self.evaluate(dataloader, return_predictions=True)
        bucket_metrics = self.evaluate_by_age_bucket(dataloader)
        
        # Build report
        lines = [
            "=" * 70,
            "AGE & GENDER PREDICTION - EVALUATION REPORT",
            "=" * 70,
            "",
            "OVERALL METRICS",
            "-" * 40,
            "",
            "Age Regression:",
            f"  Mean Absolute Error (MAE): {metrics['age_mae']:.2f} years",
            f"  Root Mean Squared Error (RMSE): {metrics['age_rmse']:.2f} years",
            f"  Mean Error (Bias): {metrics['age_me']:.2f} years",
            f"  Cumulative Score @5 years: {metrics['age_cs@5']:.1f}%",
            f"  Cumulative Score @10 years: {metrics['age_cs@10']:.1f}%",
            f"  Correlation: {metrics['age_correlation']:.4f}",
            "",
            "Gender Classification:",
            f"  Accuracy: {metrics['gender_accuracy']:.2f}%",
            f"  Precision: {metrics['gender_precision']:.2f}%",
            f"  Recall: {metrics['gender_recall']:.2f}%",
            f"  F1 Score: {metrics['gender_f1']:.2f}%",
            "",
            "Per-Class Metrics:",
            f"  Male - Precision: {metrics['gender_precision_male']:.2f}%, Recall: {metrics['gender_recall_male']:.2f}%",
            f"  Female - Precision: {metrics['gender_precision_female']:.2f}%, Recall: {metrics['gender_recall_female']:.2f}%",
            "",
            "Confusion Matrix:",
            "              Predicted",
            "              Male  Female",
            f"  Actual Male    {metrics['gender_confusion_matrix'][0][0]:5d}  {metrics['gender_confusion_matrix'][0][1]:5d}",
            f"  Actual Female  {metrics['gender_confusion_matrix'][1][0]:5d}  {metrics['gender_confusion_matrix'][1][1]:5d}",
            "",
            "-" * 40,
            "AGE BUCKET ANALYSIS",
            "-" * 40,
            ""
        ]
        
        # Age bucket table
        lines.append(f"{'Bucket':<10} {'MAE':>8} {'RMSE':>8} {'Bias':>8} {'Count':>8}")
        lines.append("-" * 50)
        
        for bucket in ['0-5', '6-12', '13-19', '20-30', '31-45', '46-60', '61-80', '81+']:
            if bucket in bucket_metrics:
                m = bucket_metrics[bucket]
                lines.append(
                    f"{bucket:<10} {m['mae']:>8.2f} {m['rmse']:>8.2f} "
                    f"{m['bias']:>8.2f} {m['count']:>8d}"
                )
        
        lines.extend([
            "",
            "-" * 40,
            "FAIRNESS ANALYSIS",
            "-" * 40,
            ""
        ])
        
        if metrics['fairness_metrics']:
            lines.append(f"{'Group':<15} {'Age MAE':>10} {'Gender Acc':>12} {'Count':>8}")
            lines.append("-" * 50)
            
            for group, m in metrics['fairness_metrics'].items():
                if group != '_disparity':
                    lines.append(
                        f"{group:<15} {m['age_mae']:>10.2f} {m['gender_accuracy']:>11.1f}% {m['count']:>8d}"
                    )
            
            if '_disparity' in metrics['fairness_metrics']:
                disp = metrics['fairness_metrics']['_disparity']
                lines.extend([
                    "",
                    "Disparity Metrics:",
                    f"  Max Age MAE Difference: {disp['age_mae_max_diff']:.2f} years",
                    f"  Max Gender Accuracy Difference: {disp['gender_acc_max_diff']:.1f}%"
                ])
        else:
            lines.append("  No demographic information available.")
        
        lines.extend([
            "",
            "=" * 70,
            "END OF REPORT",
            "=" * 70
        ])
        
        report = "\n".join(lines)
        
        # Save report if path provided
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)
            logger.info(f"Report saved to {output_path}")
        
        return report


def evaluate_model(
    checkpoint_path: str,
    data_dir: str = 'data',
    batch_size: int = 32,
    device: Optional[str] = None,
    output_dir: str = 'evaluation'
) -> Dict:
    """
    Main evaluation function.
    
    Args:
        checkpoint_path: Path to model checkpoint
        data_dir: Path to data directory
        batch_size: Batch size
        device: Device to run on
        output_dir: Output directory for reports
        
    Returns:
        Evaluation metrics dictionary
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model = create_model(
        backbone='efficientnet_b0',
        pretrained=False,
        device=device
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    
    logger.info(f"Loaded model from {checkpoint_path}")
    logger.info(f"Best MAE from training: {checkpoint.get('best_mae', 'N/A')}")
    
    # Create dataloader
    _, _, test_loader = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=4
    )
    
    # Create evaluator
    evaluator = Evaluator(model, device=device)
    
    # Generate report
    report = evaluator.generate_report(
        test_loader,
        output_path=output_dir / 'evaluation_report.txt'
    )
    
    print(report)
    
    # Get metrics for return
    metrics = evaluator.evaluate(test_loader)
    
    # Save metrics as JSON
    metrics_json = {k: v for k, v in metrics.items() if k != 'gender_confusion_matrix'}
    metrics_json['gender_confusion_matrix'] = metrics['gender_confusion_matrix'].tolist()
    
    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(metrics_json, f, indent=2, default=str)
    
    return metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Age-Gender Model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="evaluation")
    
    args = parser.parse_args()
    
    metrics = evaluate_model(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        device=args.device,
        output_dir=args.output_dir
    )
