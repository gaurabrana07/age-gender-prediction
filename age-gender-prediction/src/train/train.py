#!/usr/bin/env python3
"""
Training Module.

This module implements the training loop for the age and gender
prediction model with support for mixed precision, learning rate
scheduling, checkpointing, and logging.
"""

import os
import sys
import json
import time
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ReduceLROnPlateau,
    OneCycleLR,
    CosineAnnealingWarmRestarts
)
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.model import AgeGenderModel, create_model
from src.models.loss_functions import get_loss_function
from src.data.dataset import create_dataloaders
from src.train.metrics import MetricsCalculator, EarlyStopping, AverageMeter

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Trainer:
    """
    Model trainer with comprehensive training features.
    
    Features:
    - Mixed precision training (AMP)
    - Learning rate scheduling
    - Gradient clipping
    - Checkpointing
    - Early stopping
    - TensorBoard logging
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: Optional[Any] = None,
        device: str = 'cuda',
        checkpoint_dir: str = 'checkpoints',
        log_dir: str = 'logs',
        mixed_precision: bool = True,
        gradient_clip: float = 1.0,
        early_stopping_patience: int = 10,
        save_every: int = 5
    ):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to train on
            checkpoint_dir: Directory for checkpoints
            log_dir: Directory for logs
            mixed_precision: Use automatic mixed precision
            gradient_clip: Gradient clipping value
            early_stopping_patience: Early stopping patience
            save_every: Save checkpoint every N epochs
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.mixed_precision = mixed_precision and device == 'cuda'
        self.gradient_clip = gradient_clip
        self.save_every = save_every
        
        # Create directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Mixed precision scaler
        self.scaler = GradScaler() if self.mixed_precision else None
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            mode='min'
        )
        
        # Training state
        self.current_epoch = 0
        self.best_mae = float('inf')
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_age_mae': [],
            'val_age_mae': [],
            'train_gender_acc': [],
            'val_gender_acc': [],
            'learning_rate': []
        }
        
        # Metrics calculator
        self.metrics_calc = MetricsCalculator()
        
        logger.info(f"Trainer initialized on {device}")
        logger.info(f"Mixed precision: {self.mixed_precision}")
        logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        
        loss_meter = AverageMeter('loss')
        age_loss_meter = AverageMeter('age_loss')
        gender_loss_meter = AverageMeter('gender_loss')
        
        self.metrics_calc.reset()
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch} [Train]')
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            images = batch['image'].to(self.device)
            age_targets = batch['age'].to(self.device)
            gender_targets = batch['gender'].to(self.device)
            
            # Forward pass with optional mixed precision
            self.optimizer.zero_grad()
            
            if self.mixed_precision:
                with autocast():
                    outputs = self.model(images)
                    losses = self.criterion(
                        {'age': outputs['age'], 'gender': outputs['gender']},
                        {'age': age_targets, 'gender': gender_targets}
                    )
                    loss = losses['total']
                
                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.gradient_clip
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                losses = self.criterion(
                    {'age': outputs['age'], 'gender': outputs['gender']},
                    {'age': age_targets, 'gender': gender_targets}
                )
                loss = losses['total']
                
                loss.backward()
                
                if self.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.gradient_clip
                    )
                
                self.optimizer.step()
            
            # Update meters
            batch_size = images.size(0)
            loss_meter.update(loss.item(), batch_size)
            age_loss_meter.update(losses['age'].item(), batch_size)
            gender_loss_meter.update(losses['gender'].item(), batch_size)
            
            # Update metrics
            self.metrics_calc.update(
                outputs['age'],
                age_targets,
                outputs['gender'],
                gender_targets
            )
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}',
                'age_loss': f'{age_loss_meter.avg:.4f}',
                'gender_loss': f'{gender_loss_meter.avg:.4f}'
            })
        
        # Compute epoch metrics
        metrics = self.metrics_calc.compute_all()
        
        return {
            'loss': loss_meter.avg,
            'age_loss': age_loss_meter.avg,
            'gender_loss': gender_loss_meter.avg,
            'age_mae': metrics['age_mae'],
            'gender_accuracy': metrics['gender_accuracy']
        }
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate the model.
        
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        
        loss_meter = AverageMeter('loss')
        age_loss_meter = AverageMeter('age_loss')
        gender_loss_meter = AverageMeter('gender_loss')
        
        self.metrics_calc.reset()
        
        pbar = tqdm(self.val_loader, desc=f'Epoch {self.current_epoch} [Val]')
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            age_targets = batch['age'].to(self.device)
            gender_targets = batch['gender'].to(self.device)
            
            # Forward pass
            if self.mixed_precision:
                with autocast():
                    outputs = self.model(images)
                    losses = self.criterion(
                        {'age': outputs['age'], 'gender': outputs['gender']},
                        {'age': age_targets, 'gender': gender_targets}
                    )
            else:
                outputs = self.model(images)
                losses = self.criterion(
                    {'age': outputs['age'], 'gender': outputs['gender']},
                    {'age': age_targets, 'gender': gender_targets}
                )
            
            # Update meters
            batch_size = images.size(0)
            loss_meter.update(losses['total'].item(), batch_size)
            age_loss_meter.update(losses['age'].item(), batch_size)
            gender_loss_meter.update(losses['gender'].item(), batch_size)
            
            # Update metrics
            self.metrics_calc.update(
                outputs['age'],
                age_targets,
                outputs['gender'],
                gender_targets
            )
            
            pbar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}',
                'age_mae': f'{age_loss_meter.avg:.4f}'
            })
        
        # Compute metrics
        metrics = self.metrics_calc.compute_all()
        
        return {
            'loss': loss_meter.avg,
            'age_loss': age_loss_meter.avg,
            'gender_loss': gender_loss_meter.avg,
            'age_mae': metrics['age_mae'],
            'gender_accuracy': metrics['gender_accuracy'],
            'age_cs@5': metrics['age_cs@5'],
            'age_cs@10': metrics['age_cs@10'],
            'confusion_matrix': metrics['gender_confusion_matrix']
        }
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """
        Save model checkpoint.
        
        Args:
            filename: Checkpoint filename
            is_best: Whether this is the best model
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_mae': self.best_mae,
            'history': self.history,
            'config': {
                'mixed_precision': self.mixed_precision,
                'gradient_clip': self.gradient_clip
            }
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint: {path}")
        
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model: {best_path}")
    
    def load_checkpoint(self, path: str):
        """
        Load model checkpoint.
        
        Args:
            path: Path to checkpoint
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_mae = checkpoint['best_mae']
        self.history = checkpoint['history']
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self, num_epochs: int, resume_from: Optional[str] = None):
        """
        Train the model.
        
        Args:
            num_epochs: Number of epochs to train
            resume_from: Optional checkpoint to resume from
        """
        if resume_from is not None:
            self.load_checkpoint(resume_from)
        
        start_epoch = self.current_epoch
        
        logger.info(f"Starting training for {num_epochs} epochs")
        logger.info(f"Training samples: {len(self.train_loader.dataset)}")
        logger.info(f"Validation samples: {len(self.val_loader.dataset)}")
        
        for epoch in range(start_epoch, start_epoch + num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['age_mae'])
                else:
                    self.scheduler.step()
            
            # Log metrics
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_age_mae'].append(train_metrics['age_mae'])
            self.history['val_age_mae'].append(val_metrics['age_mae'])
            self.history['train_gender_acc'].append(train_metrics['gender_accuracy'])
            self.history['val_gender_acc'].append(val_metrics['gender_accuracy'])
            self.history['learning_rate'].append(current_lr)
            
            # Print epoch summary
            logger.info(
                f"Epoch {epoch}: "
                f"Train Loss={train_metrics['loss']:.4f}, "
                f"Val Loss={val_metrics['loss']:.4f}, "
                f"Train MAE={train_metrics['age_mae']:.2f}, "
                f"Val MAE={val_metrics['age_mae']:.2f}, "
                f"Train Acc={train_metrics['gender_accuracy']:.2f}%, "
                f"Val Acc={val_metrics['gender_accuracy']:.2f}%, "
                f"LR={current_lr:.6f}"
            )
            
            # Save best model
            is_best = val_metrics['age_mae'] < self.best_mae
            if is_best:
                self.best_mae = val_metrics['age_mae']
            
            # Save checkpoint
            if (epoch + 1) % self.save_every == 0 or is_best:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pth', is_best)
            
            # Early stopping
            if self.early_stopping(val_metrics['age_mae'], self.model):
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break
        
        # Restore best model
        self.early_stopping.restore(self.model)
        
        # Save final checkpoint
        self.save_checkpoint('final_model.pth')
        
        # Save training history
        history_path = self.log_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            serializable_history = {}
            for k, v in self.history.items():
                if isinstance(v, list):
                    serializable_history[k] = [float(x) if hasattr(x, 'item') else x for x in v]
                else:
                    serializable_history[k] = v
            json.dump(serializable_history, f, indent=2)
        
        logger.info(f"Training complete. Best MAE: {self.best_mae:.2f}")
        
        return self.history


def train_model(
    data_dir: str = 'data',
    backbone: str = 'efficientnet_b0',
    batch_size: int = 32,
    num_epochs: int = 50,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    scheduler_type: str = 'cosine',
    mixed_precision: bool = True,
    device: Optional[str] = None,
    checkpoint_dir: str = 'checkpoints',
    resume_from: Optional[str] = None
) -> Dict:
    """
    Main training function.
    
    Args:
        data_dir: Path to data directory
        backbone: Model backbone architecture
        batch_size: Training batch size
        num_epochs: Number of training epochs
        learning_rate: Initial learning rate
        weight_decay: Weight decay for optimizer
        scheduler_type: LR scheduler type
        mixed_precision: Use mixed precision training
        device: Training device
        checkpoint_dir: Checkpoint directory
        resume_from: Resume from checkpoint
        
    Returns:
        Training history dictionary
    """
    # Set device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    logger.info(f"Training on {device}")
    
    # Create dataloaders
    train_loader, val_loader, _ = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=4
    )
    
    # Create model
    model = create_model(
        backbone=backbone,
        pretrained=True,
        device=device
    )
    
    # Create loss function
    criterion = get_loss_function(
        loss_type='standard',
        age_loss='mae',
        gender_loss='cross_entropy'
    )
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    # Create scheduler
    if scheduler_type == 'cosine':
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=learning_rate * 0.01
        )
    elif scheduler_type == 'plateau':
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5
        )
    elif scheduler_type == 'onecycle':
        scheduler = OneCycleLR(
            optimizer,
            max_lr=learning_rate,
            epochs=num_epochs,
            steps_per_epoch=len(train_loader)
        )
    else:
        scheduler = None
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        checkpoint_dir=checkpoint_dir,
        mixed_precision=mixed_precision
    )
    
    # Train
    history = trainer.train(num_epochs, resume_from=resume_from)
    
    return history


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Age-Gender Model")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--backbone", type=str, default="efficientnet_b0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--scheduler", type=str, default="cosine")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None)
    
    args = parser.parse_args()
    
    history = train_model(
        data_dir=args.data_dir,
        backbone=args.backbone,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        scheduler_type=args.scheduler,
        mixed_precision=not args.no_amp,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume
    )
