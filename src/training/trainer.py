"""
Training loop for acoustic landmark detection.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Callable, List, Tuple, Any
from tqdm import tqdm
import json
import time

# Optional wandb import
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from .metrics import compute_frame_metrics, extract_landmarks_from_probs, compute_landmark_metrics, MetricTracker
from .losses import create_loss


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'max'
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return self.should_stop


class Trainer:
    """
    Trainer for acoustic landmark detection models.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        loss_fn: Optional[nn.Module] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        output_dir: str = 'outputs',
        experiment_name: str = 'landmark_detector',
        use_amp: bool = True,
        gradient_clip: float = 1.0,
        log_interval: int = 10,
        eval_interval: int = 1,
        use_wandb: bool = False,
        wandb_project: str = 'landmark-detection',
        wandb_config: Optional[Dict[str, Any]] = None,
        num_classes: int = 9
    ):
        """
        Initialize trainer.

        Args:
            model: The model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer (default: AdamW)
            scheduler: Learning rate scheduler
            loss_fn: Loss function
            device: Device to train on
            output_dir: Directory for outputs
            experiment_name: Name of this experiment
            use_amp: Use automatic mixed precision
            gradient_clip: Gradient clipping value
            log_interval: Log every N batches
            eval_interval: Evaluate every N epochs
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.use_amp = use_amp and device == 'cuda'
        self.gradient_clip = gradient_clip
        self.log_interval = log_interval
        self.eval_interval = eval_interval
        self.num_classes = num_classes

        # Output directory
        self.output_dir = Path(output_dir) / experiment_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Optimizer
        if optimizer is None:
            self.optimizer = AdamW(
                model.parameters(),
                lr=1e-4,
                weight_decay=0.01,
                betas=(0.9, 0.98)
            )
        else:
            self.optimizer = optimizer

        # Scheduler
        self.scheduler = scheduler

        # Loss function
        if loss_fn is None:
            self.loss_fn = create_loss('weighted_ce')
        else:
            self.loss_fn = loss_fn

        # Mixed precision scaler
        self.scaler = GradScaler() if self.use_amp else None

        # Metrics tracker
        self.train_metrics = MetricTracker()
        self.val_metrics = MetricTracker()

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_f1': [],
            'val_f1': [],
            'learning_rate': []
        }

        # Best model tracking
        self.best_val_f1 = 0.0
        self.best_epoch = 0

        # Weights & Biases integration
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(
                project=wandb_project,
                name=experiment_name,
                config=wandb_config or {},
                dir=str(self.output_dir)
            )
            wandb.watch(self.model, log='all', log_freq=100)
            print(f"W&B initialized: {wandb.run.url}")

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        self.train_metrics.reset()

        total_loss = 0.0
        num_batches = len(self.train_loader)

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')

        for batch_idx, (features, labels, masks) in enumerate(pbar):
            # Move to device
            features = features.to(self.device)
            labels = labels.to(self.device)
            masks = masks.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast():
                    output = self.model(features, masks)
                    # Handle per-category model outputs (dict)
                    if isinstance(output, dict):
                        logits, _ = self.model.merge_predictions(
                            {k: torch.softmax(v, dim=-1) for k, v in output.items()}
                        )
                    else:
                        logits = output
                    loss = self.loss_fn(logits, labels, masks)

                # Backward pass with scaling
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
                output = self.model(features, masks)
                # Handle per-category model outputs (dict)
                if isinstance(output, dict):
                    logits, _ = self.model.merge_predictions(
                        {k: torch.softmax(v, dim=-1) for k, v in output.items()}
                    )
                else:
                    logits = output
                loss = self.loss_fn(logits, labels, masks)

                loss.backward()

                if self.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.gradient_clip
                    )

                self.optimizer.step()

            # Update metrics
            total_loss += loss.item()

            with torch.no_grad():
                predictions = logits.argmax(dim=-1)
                batch_metrics = compute_frame_metrics(predictions, labels, masks, num_classes=self.num_classes)
                self.train_metrics.update(batch_metrics, features.shape[0])

            # Update progress bar
            if batch_idx % self.log_interval == 0:
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'f1': f'{batch_metrics["macro_f1"]:.4f}'
                })

        # Compute epoch metrics
        avg_loss = total_loss / num_batches
        epoch_metrics = self.train_metrics.compute()
        epoch_metrics['loss'] = avg_loss

        return epoch_metrics

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        self.val_metrics.reset()

        total_loss = 0.0
        num_batches = len(self.val_loader)

        all_pred_landmarks = []
        all_target_landmarks = []

        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch} [Val]')

        for features, labels, masks in pbar:
            features = features.to(self.device)
            labels = labels.to(self.device)
            masks = masks.to(self.device)

            # Forward pass
            if self.use_amp:
                with autocast():
                    output = self.model(features, masks)
                    # Handle per-category model outputs (dict)
                    if isinstance(output, dict):
                        logits, _ = self.model.merge_predictions(
                            {k: torch.softmax(v, dim=-1) for k, v in output.items()}
                        )
                    else:
                        logits = output
                    loss = self.loss_fn(logits, labels, masks)
            else:
                output = self.model(features, masks)
                # Handle per-category model outputs (dict)
                if isinstance(output, dict):
                    logits, _ = self.model.merge_predictions(
                        {k: torch.softmax(v, dim=-1) for k, v in output.items()}
                    )
                else:
                    logits = output
                loss = self.loss_fn(logits, labels, masks)

            total_loss += loss.item()

            # Frame-level metrics
            predictions = logits.argmax(dim=-1)
            batch_metrics = compute_frame_metrics(predictions, labels, masks, num_classes=self.num_classes)
            self.val_metrics.update(batch_metrics, features.shape[0])

            # Landmark-level metrics (using peak detection)
            probs = torch.softmax(logits, dim=-1) if not isinstance(output, dict) else logits
            pred_lms = extract_landmarks_from_probs(probs)
            all_pred_landmarks.extend(pred_lms)

            # Convert soft labels to target landmarks
            for i in range(labels.shape[0]):
                target_lms = []
                if labels.dim() == 3:
                    label_classes = labels[i].argmax(dim=-1)
                else:
                    label_classes = labels[i]

                # Find landmark positions (non-background)
                for frame_idx in range(label_classes.shape[0]):
                    cls = label_classes[frame_idx].item()
                    if cls > 0 and masks[i, frame_idx] > 0:
                        # Check if it's a local maximum
                        if labels.dim() == 3:
                            cls_prob = labels[i, frame_idx, cls].item()
                            if frame_idx > 0 and frame_idx < label_classes.shape[0] - 1:
                                if (cls_prob > labels[i, frame_idx-1, cls].item() and
                                    cls_prob > labels[i, frame_idx+1, cls].item()):
                                    time_sec = frame_idx * 0.01  # 10ms frame shift
                                    target_lms.append((time_sec, cls))
                        else:
                            # For hard labels, check transitions
                            if frame_idx == 0 or label_classes[frame_idx-1] != cls:
                                time_sec = frame_idx * 0.01
                                target_lms.append((time_sec, cls))

                all_target_landmarks.append(target_lms)

        # Compute epoch metrics
        avg_loss = total_loss / num_batches
        epoch_metrics = self.val_metrics.compute()
        epoch_metrics['loss'] = avg_loss

        # Compute landmark-level metrics
        if all_pred_landmarks and all_target_landmarks:
            landmark_metrics = compute_landmark_metrics(all_pred_landmarks, all_target_landmarks, num_classes=self.num_classes)
            epoch_metrics.update(landmark_metrics)

        return epoch_metrics

    def train(
        self,
        num_epochs: int,
        early_stopping_patience: int = 15,
        save_best: bool = True,
        save_every: int = 0
    ) -> Dict[str, List[float]]:
        """
        Main training loop.

        Args:
            num_epochs: Number of epochs to train
            early_stopping_patience: Patience for early stopping (0 to disable)
            save_best: Save best model based on validation F1
            save_every: Save checkpoint every N epochs (0 to disable)

        Returns:
            Training history
        """
        early_stopping = EarlyStopping(patience=early_stopping_patience, mode='max') \
                        if early_stopping_patience and early_stopping_patience > 0 else None

        print(f"\nStarting training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Output directory: {self.output_dir}")
        print("-" * 60)

        start_time = time.time()

        for epoch in range(1, num_epochs + 1):
            # Train
            train_metrics = self.train_epoch(epoch)

            # Validate
            val_metrics = self.validate(epoch)

            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, CosineAnnealingWarmRestarts):
                    self.scheduler.step()
                else:
                    self.scheduler.step()

            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']

            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_f1'].append(train_metrics['macro_f1'])
            self.history['val_f1'].append(val_metrics['macro_f1'])
            self.history['learning_rate'].append(current_lr)

            # Log to Weights & Biases
            if self.use_wandb:
                wandb_log = {
                    'epoch': epoch,
                    'train/loss': train_metrics['loss'],
                    'train/macro_f1': train_metrics['macro_f1'],
                    'val/loss': val_metrics['loss'],
                    'val/macro_f1': val_metrics['macro_f1'],
                    'learning_rate': current_lr,
                }
                # Add per-class metrics
                for key, value in val_metrics.items():
                    if key.startswith(('precision_', 'recall_', 'f1_', 'landmark_')):
                        wandb_log[f'val/{key}'] = value
                wandb.log(wandb_log)

            # Print epoch summary
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"  Train Loss: {train_metrics['loss']:.4f}, F1: {train_metrics['macro_f1']:.4f}")
            print(f"  Val   Loss: {val_metrics['loss']:.4f}, F1: {val_metrics['macro_f1']:.4f}")
            if 'landmark_macro_f1' in val_metrics:
                print(f"  Landmark F1: {val_metrics['landmark_macro_f1']:.4f}")
            print(f"  LR: {current_lr:.6f}")

            # Save best model
            if save_best and val_metrics['macro_f1'] > self.best_val_f1:
                self.best_val_f1 = val_metrics['macro_f1']
                self.best_epoch = epoch
                self.save_checkpoint('best_model.pt', epoch, val_metrics)
                print(f"  * New best model (F1: {self.best_val_f1:.4f})")

            # Save periodic checkpoint
            if save_every > 0 and epoch % save_every == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pt', epoch, val_metrics)

            # Early stopping
            if early_stopping is not None:
                if early_stopping(val_metrics['macro_f1']):
                    print(f"\nEarly stopping at epoch {epoch}")
                    break

        # Training complete
        elapsed_time = time.time() - start_time
        print("\n" + "=" * 60)
        print(f"Training complete in {elapsed_time/60:.1f} minutes")
        print(f"Best validation F1: {self.best_val_f1:.4f} at epoch {self.best_epoch}")

        # Save final model and history
        self.save_checkpoint('final_model.pt', epoch, val_metrics)
        self.save_history()

        # Finalize W&B run
        if self.use_wandb:
            # Log final summary
            wandb.summary['best_val_f1'] = self.best_val_f1
            wandb.summary['best_epoch'] = self.best_epoch
            wandb.summary['training_time_minutes'] = elapsed_time / 60

            # Save best model as artifact
            artifact = wandb.Artifact(
                name=f'model-{wandb.run.id}',
                type='model',
                description=f'Best model with F1={self.best_val_f1:.4f}'
            )
            artifact.add_file(str(self.output_dir / 'best_model.pt'))
            wandb.log_artifact(artifact)

            wandb.finish()

        return self.history

    def save_checkpoint(
        self,
        filename: str,
        epoch: int,
        metrics: Dict[str, float]
    ):
        """Save a model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'best_val_f1': self.best_val_f1
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        torch.save(checkpoint, self.output_dir / filename)

    def load_checkpoint(self, filepath: str):
        """Load a model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if 'scheduler_state_dict' in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.best_val_f1 = checkpoint.get('best_val_f1', 0.0)

        return checkpoint['epoch'], checkpoint.get('metrics', {})

    def save_history(self):
        """Save training history to JSON."""
        with open(self.output_dir / 'history.json', 'w') as f:
            json.dump(self.history, f, indent=2)

    def plot_history(self, save: bool = True):
        """Plot training curves."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Loss
        axes[0].plot(self.history['train_loss'], label='Train')
        axes[0].plot(self.history['val_loss'], label='Val')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Loss')
        axes[0].legend()

        # F1
        axes[1].plot(self.history['train_f1'], label='Train')
        axes[1].plot(self.history['val_f1'], label='Val')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('F1 Score')
        axes[1].set_title('Macro F1')
        axes[1].legend()

        # Learning rate
        axes[2].plot(self.history['learning_rate'])
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Learning Rate')
        axes[2].set_title('Learning Rate')

        plt.tight_layout()

        if save:
            plt.savefig(self.output_dir / 'training_curves.png', dpi=150)
            plt.close()
        else:
            plt.show()


if __name__ == '__main__':
    print("Trainer module loaded successfully.")
