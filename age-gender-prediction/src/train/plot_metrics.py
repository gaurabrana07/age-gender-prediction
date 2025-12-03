#!/usr/bin/env python3
"""
Plotting Module for Training Metrics.

This module provides visualization functions for training history
and evaluation metrics.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def plot_training_history(
    history: Dict[str, List[float]],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 12)
):
    """
    Plot training history curves.
    
    Args:
        history: Dictionary with training history
        output_path: Optional path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('Training History', fontsize=16, fontweight='bold')
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss curves
    ax = axes[0, 0]
    ax.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training & Validation Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Age MAE curves
    ax = axes[0, 1]
    ax.plot(epochs, history['train_age_mae'], 'b-', label='Train MAE', linewidth=2)
    ax.plot(epochs, history['val_age_mae'], 'r-', label='Val MAE', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('MAE (years)')
    ax.set_title('Age Mean Absolute Error')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Mark best MAE
    best_epoch = np.argmin(history['val_age_mae'])
    best_mae = history['val_age_mae'][best_epoch]
    ax.axvline(x=best_epoch + 1, color='g', linestyle='--', alpha=0.7)
    ax.annotate(f'Best: {best_mae:.2f}', xy=(best_epoch + 1, best_mae),
                xytext=(best_epoch + 5, best_mae + 2),
                arrowprops=dict(arrowstyle='->', color='green'),
                fontsize=10)
    
    # Gender accuracy curves
    ax = axes[1, 0]
    ax.plot(epochs, history['train_gender_acc'], 'b-', label='Train Acc', linewidth=2)
    ax.plot(epochs, history['val_gender_acc'], 'r-', label='Val Acc', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Gender Classification Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Learning rate
    ax = axes[1, 1]
    ax.plot(epochs, history['learning_rate'], 'g-', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved training history plot to {output_path}")
    
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str] = ['Male', 'Female'],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 6)
):
    """
    Plot confusion matrix heatmap.
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        output_path: Optional path to save figure
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Normalize
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # Create heatmap
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt='.1f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        annot_kws={'size': 14}
    )
    
    # Add raw counts
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j + 0.5, i + 0.7, f'(n={cm[i, j]})',
                   ha='center', va='center', fontsize=10, color='gray')
    
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title('Gender Classification Confusion Matrix (%)', fontsize=14)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved confusion matrix to {output_path}")
    
    return fig


def plot_age_bucket_mae(
    bucket_metrics: Dict[str, Dict[str, float]],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6)
):
    """
    Plot MAE per age bucket.
    
    Args:
        bucket_metrics: Dictionary with metrics per bucket
        output_path: Optional path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Sort buckets
    bucket_order = ['0-5', '6-12', '13-19', '20-30', '31-45', '46-60', '61-80', '81+']
    buckets = [b for b in bucket_order if b in bucket_metrics]
    
    mae_values = [bucket_metrics[b]['mae'] for b in buckets]
    counts = [bucket_metrics[b]['count'] for b in buckets]
    
    # MAE bar chart
    ax = axes[0]
    bars = ax.bar(buckets, mae_values, color=sns.color_palette("husl", len(buckets)))
    ax.set_xlabel('Age Bucket')
    ax.set_ylabel('MAE (years)')
    ax.set_title('Mean Absolute Error by Age Bucket')
    ax.set_xticklabels(buckets, rotation=45, ha='right')
    
    # Add value labels
    for bar, mae in zip(bars, mae_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
               f'{mae:.1f}', ha='center', va='bottom', fontsize=9)
    
    # Sample count bar chart
    ax = axes[1]
    bars = ax.bar(buckets, counts, color=sns.color_palette("husl", len(buckets)))
    ax.set_xlabel('Age Bucket')
    ax.set_ylabel('Sample Count')
    ax.set_title('Sample Distribution by Age Bucket')
    ax.set_xticklabels(buckets, rotation=45, ha='right')
    
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
               f'{count}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved age bucket MAE plot to {output_path}")
    
    return fig


def plot_prediction_distribution(
    predictions: Dict[str, List[float]],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5)
):
    """
    Plot prediction distribution analysis.
    
    Args:
        predictions: Dictionary with predictions
        output_path: Optional path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    age_pred = np.array(predictions['age_pred'])
    age_true = np.array(predictions['age_true'])
    
    # Scatter plot: predicted vs true age
    ax = axes[0]
    ax.scatter(age_true, age_pred, alpha=0.3, s=10)
    ax.plot([0, 100], [0, 100], 'r--', linewidth=2, label='Perfect prediction')
    ax.set_xlabel('True Age')
    ax.set_ylabel('Predicted Age')
    ax.set_title('Predicted vs True Age')
    ax.legend()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    
    # Error distribution
    ax = axes[1]
    errors = age_pred - age_true
    ax.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax.axvline(x=np.mean(errors), color='g', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(errors):.2f}')
    ax.set_xlabel('Prediction Error (years)')
    ax.set_ylabel('Frequency')
    ax.set_title('Age Prediction Error Distribution')
    ax.legend()
    
    # Absolute error by true age
    ax = axes[2]
    abs_errors = np.abs(errors)
    
    # Bin by true age
    bins = np.arange(0, 105, 10)
    bin_indices = np.digitize(age_true, bins)
    
    bin_means = []
    bin_stds = []
    bin_centers = []
    
    for i in range(1, len(bins)):
        mask = bin_indices == i
        if mask.sum() > 0:
            bin_means.append(np.mean(abs_errors[mask]))
            bin_stds.append(np.std(abs_errors[mask]))
            bin_centers.append((bins[i-1] + bins[i]) / 2)
    
    ax.errorbar(bin_centers, bin_means, yerr=bin_stds, fmt='o-', capsize=5)
    ax.set_xlabel('True Age')
    ax.set_ylabel('Mean Absolute Error (years)')
    ax.set_title('MAE by Age Range')
    ax.set_xlim(0, 100)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved prediction distribution to {output_path}")
    
    return fig


def plot_fairness_analysis(
    fairness_metrics: Dict[str, Dict[str, float]],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 5)
):
    """
    Plot fairness analysis across demographic groups.
    
    Args:
        fairness_metrics: Dictionary with metrics per group
        output_path: Optional path to save figure
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    groups = [g for g in fairness_metrics.keys() if g != '_disparity']
    
    age_maes = [fairness_metrics[g]['age_mae'] for g in groups]
    gender_accs = [fairness_metrics[g]['gender_accuracy'] for g in groups]
    
    # Age MAE by group
    ax = axes[0]
    colors = sns.color_palette("husl", len(groups))
    bars = ax.bar(groups, age_maes, color=colors)
    ax.set_xlabel('Demographic Group')
    ax.set_ylabel('Age MAE (years)')
    ax.set_title('Age Prediction MAE by Group')
    ax.axhline(y=np.mean(age_maes), color='r', linestyle='--',
               label=f'Mean: {np.mean(age_maes):.2f}')
    ax.legend()
    
    for bar, mae in zip(bars, age_maes):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
               f'{mae:.1f}', ha='center', va='bottom')
    
    # Gender accuracy by group
    ax = axes[1]
    bars = ax.bar(groups, gender_accs, color=colors)
    ax.set_xlabel('Demographic Group')
    ax.set_ylabel('Gender Accuracy (%)')
    ax.set_title('Gender Accuracy by Group')
    ax.axhline(y=np.mean(gender_accs), color='r', linestyle='--',
               label=f'Mean: {np.mean(gender_accs):.1f}%')
    ax.set_ylim(0, 100)
    ax.legend()
    
    for bar, acc in zip(bars, gender_accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
               f'{acc:.1f}%', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved fairness analysis to {output_path}")
    
    return fig


def generate_all_plots(
    history_path: str,
    metrics_path: str,
    output_dir: str = 'plots'
):
    """
    Generate all visualization plots.
    
    Args:
        history_path: Path to training history JSON
        metrics_path: Path to evaluation metrics JSON
        output_dir: Output directory for plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load history
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    # Load metrics
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    # Plot training history
    plot_training_history(
        history,
        output_path=output_dir / 'training_history.png'
    )
    
    # Plot confusion matrix
    if 'gender_confusion_matrix' in metrics:
        cm = np.array(metrics['gender_confusion_matrix'])
        plot_confusion_matrix(
            cm,
            output_path=output_dir / 'confusion_matrix.png'
        )
    
    # Plot age bucket metrics
    if 'age_bucket_metrics' in metrics:
        plot_age_bucket_mae(
            metrics['age_bucket_metrics'],
            output_path=output_dir / 'age_bucket_mae.png'
        )
    
    # Plot fairness metrics
    if 'fairness_metrics' in metrics and metrics['fairness_metrics']:
        plot_fairness_analysis(
            metrics['fairness_metrics'],
            output_path=output_dir / 'fairness_analysis.png'
        )
    
    logger.info(f"All plots saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate training/evaluation plots")
    parser.add_argument("--history", type=str, default="logs/training_history.json")
    parser.add_argument("--metrics", type=str, default="evaluation/metrics.json")
    parser.add_argument("--output-dir", type=str, default="plots")
    
    args = parser.parse_args()
    
    generate_all_plots(
        history_path=args.history,
        metrics_path=args.metrics,
        output_dir=args.output_dir
    )
