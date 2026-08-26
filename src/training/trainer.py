"""
Training loop for acoustic landmark detection.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.amp import GradScaler, autocast
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Callable, List, Tuple, Any
from tqdm import tqdm
import json
import time
import contextlib

# Optional wandb import
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from .metrics import extract_landmarks_from_probs, compute_landmark_metrics, MetricTracker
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
        scheduler_step: str = 'epoch',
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
        wandb_watch: bool = False,
        num_classes: int = 9,
        class_names: Optional[List[str]] = None,
        frame_shift_ms: float = 10.0,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize trainer.

        Args:
            model: The model to train
            train_loader: Training data loader
            val_loader: Validation data loader (must NOT be the test set).
                If its batches carry a 4th element (true landmark lists, see
                collate_fn_with_landmarks), landmark-level validation metrics
                are computed against the real annotation times.
            optimizer: Optimizer (default: AdamW)
            scheduler: Learning rate scheduler
            scheduler_step: 'batch' to step the scheduler every optimizer step
                (warmup+cosine), 'epoch' to step once per epoch
            loss_fn: Loss function
            device: Device to train on (e.g. 'cuda', 'cuda:0', 'cpu')
            output_dir: Directory for outputs
            experiment_name: Name of this experiment
            use_amp: Use automatic mixed precision (bf16 when supported)
            gradient_clip: Gradient clipping value
            log_interval: Log every N batches
            eval_interval: Evaluate every N epochs
            wandb_watch: Log parameter/gradient histograms to W&B (heavy; off by default)
            num_classes: Number of classes including background
            class_names: Index-aligned class names (defaults to the 9-class landmark set)
            frame_shift_ms: Feature frame shift in ms (10 for mel, 20 for wav2vec2/HuBERT)
            config: Full experiment config dict, embedded in every checkpoint so
                downstream tools can rebuild the model without hardcoding
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.device_type = torch.device(device).type
        self.gradient_clip = gradient_clip
        self.log_interval = log_interval
        self.eval_interval = eval_interval
        self.num_classes = num_classes
        self.class_names = class_names
        self.frame_shift_ms = frame_shift_ms
        self.config = config

        # Mixed precision: bf16 needs no GradScaler; fp16 does
        self.use_amp = use_amp and self.device_type == 'cuda'
        if self.use_amp and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16
        else:
            self.amp_dtype = torch.float16
        self.scaler = GradScaler(self.device_type) \
            if (self.use_amp and self.amp_dtype == torch.float16) else None
        if self.use_amp:
            print(f"AMP enabled ({'bf16' if self.amp_dtype == torch.bfloat16 else 'fp16'})")

        # Scheduler stepping mode
        assert scheduler_step in ('batch', 'epoch')
        self.scheduler_step = scheduler_step
        self.global_step = 0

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

        # Metrics trackers (accumulate global tp/fp/fn per epoch)
        self.train_metrics = MetricTracker(num_classes=num_classes, class_names=class_names)
        self.val_metrics = MetricTracker(num_classes=num_classes, class_names=class_names)

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_f1': [],
            'val_f1': [],
            'val_landmark_f1': [],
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
            if wandb_watch:
                wandb.watch(self.model, log='all', log_freq=100)
            print(f"W&B initialized: {wandb.run.url}")

    def _autocast(self):
        if self.use_amp:
            return autocast(self.device_type, dtype=self.amp_dtype)
        return contextlib.nullcontext()

    def _forward(self, features, labels, masks):
        """Forward pass returning (logits, loss). Handles per-category dict outputs."""
        output = self.model(features, masks)
        if isinstance(output, dict):
            # merge_predictions returns normalized probabilities; convert back to
            # log-space so the loss's log_softmax is exact (avoids double softmax)
            probs, _ = self.model.merge_predictions(
                {k: torch.softmax(v, dim=-1) for k, v in output.items()}
            )
            logits = torch.log(probs + 1e-9)
        else:
            logits = output
        loss = self.loss_fn(logits, labels, masks)
        return logits, loss

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        self.train_metrics.reset()

        total_loss = 0.0
        num_batches = len(self.train_loader)

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')

        for batch_idx, batch in enumerate(pbar):
            features, labels, masks = batch[0], batch[1], batch[2]
            features = features.to(self.device)
            labels = labels.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()

            with self._autocast():
                logits, loss = self._forward(features, labels, masks)

            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if self.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip
                    )
                self.optimizer.step()

            if self.scheduler is not None and self.scheduler_step == 'batch':
                self.scheduler.step()
            self.global_step += 1

            # Update metrics
            total_loss += loss.item()

            with torch.no_grad():
                predictions = logits.argmax(dim=-1)
                batch_metrics = self.train_metrics.update(predictions, labels, masks)

            # Update progress bar
            if batch_idx % self.log_interval == 0:
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'f1': f'{batch_metrics["macro_f1"]:.4f}',
                    'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
                })

        # Compute epoch metrics from globally accumulated counts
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

        for batch in pbar:
            features, labels, masks = batch[0], batch[1], batch[2]
            true_landmarks = batch[3] if len(batch) > 3 else None

            features = features.to(self.device)
            labels = labels.to(self.device)
            masks = masks.to(self.device)

            with self._autocast():
                logits, loss = self._forward(features, labels, masks)
            logits = logits.float()

            total_loss += loss.item()

            # Frame-level metrics
            predictions = logits.argmax(dim=-1)
            self.val_metrics.update(predictions, labels, masks)

            # Landmark-level metrics (peak detection on probabilities)
            probs = torch.softmax(logits, dim=-1)
            pred_lms = extract_landmarks_from_probs(
                probs, frame_shift_ms=self.frame_shift_ms
            )
            all_pred_landmarks.extend(pred_lms)

            if true_landmarks is not None:
                # Ground truth from the actual annotation times
                all_target_landmarks.extend(
                    [[(t, cls) for t, cls in sample_lms] for sample_lms in true_landmarks]
                )
            else:
                # Fallback: approximate targets from label argmax transitions
                all_target_landmarks.extend(
                    self._targets_from_labels(labels, masks)
                )

        # Compute epoch metrics
        avg_loss = total_loss / num_batches
        epoch_metrics = self.val_metrics.compute()
        epoch_metrics['loss'] = avg_loss

        # Compute landmark-level metrics
        if all_pred_landmarks and all_target_landmarks:
            landmark_metrics = compute_landmark_metrics(
                all_pred_landmarks, all_target_landmarks,
                num_classes=self.num_classes, class_names=self.class_names
            )
            epoch_metrics.update(landmark_metrics)

        return epoch_metrics

    def _targets_from_labels(self, labels, masks) -> List[List[Tuple[float, int]]]:
        """
        Approximate target landmarks from frame labels (fallback when the loader
        does not provide true landmark times). Uses the configured frame shift.
        """
        frame_shift_sec = self.frame_shift_ms / 1000.0
        batch_targets = []
        for i in range(labels.shape[0]):
            target_lms = []
            if labels.dim() == 3:
                label_classes = labels[i].argmax(dim=-1)
            else:
                label_classes = labels[i]

            prev_cls = 0
            for frame_idx in range(label_classes.shape[0]):
                cls = int(label_classes[frame_idx].item())
                if cls > 0 and masks[i, frame_idx] > 0 and cls != prev_cls:
                    target_lms.append((frame_idx * frame_shift_sec, cls))
                prev_cls = cls
            batch_targets.append(target_lms)
        return batch_targets

    def _selection_metric(self, val_metrics: Dict[str, float]) -> float:
        """Metric used for best-model selection and early stopping."""
        return val_metrics.get('landmark_macro_f1', val_metrics['macro_f1'])

    def train(
        self,
        num_epochs: int,
        early_stopping_patience: int = 15,
        save_best: bool = True,
        save_every: int = 0,
        start_epoch: int = 1
    ) -> Dict[str, List[float]]:
        """
        Main training loop.

        Args:
            num_epochs: Total number of epochs to train (absolute, not additional)
            early_stopping_patience: Patience for early stopping (0 to disable)
            save_best: Save best model based on the validation selection metric
            save_every: Save checkpoint every N epochs (0 to disable)
            start_epoch: First epoch number (use load_checkpoint()'s epoch+1 to resume)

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
        if start_epoch > 1:
            print(f"Resuming at epoch {start_epoch} (global step {self.global_step})")
        print("-" * 60)

        start_time = time.time()
        epoch = start_epoch - 1

        for epoch in range(start_epoch, num_epochs + 1):
            # Train
            train_metrics = self.train_epoch(epoch)

            # Validate
            val_metrics = self.validate(epoch)
            selection_score = self._selection_metric(val_metrics)

            # Update scheduler (per-epoch mode)
            if self.scheduler is not None and self.scheduler_step == 'epoch':
                self.scheduler.step()

            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']

            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_f1'].append(train_metrics['macro_f1'])
            self.history['val_f1'].append(val_metrics['macro_f1'])
            self.history['val_landmark_f1'].append(
                val_metrics.get('landmark_macro_f1', 0.0)
            )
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
            if save_best and selection_score > self.best_val_f1:
                self.best_val_f1 = selection_score
                self.best_epoch = epoch
                self.save_checkpoint('best_model.pt', epoch, val_metrics)
                print(f"  * New best model (F1: {self.best_val_f1:.4f})")

            # Save periodic checkpoint
            if save_every > 0 and epoch % save_every == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pt', epoch, val_metrics)

            # Early stopping
            if early_stopping is not None:
                if early_stopping(selection_score):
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
        """Save a model checkpoint (includes the experiment config)."""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'best_val_f1': self.best_val_f1,
            'best_epoch': self.best_epoch,
            'history': self.history,
            'config': self.config
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        torch.save(checkpoint, self.output_dir / filename)

    def load_checkpoint(self, filepath: str):
        """
        Load a model checkpoint, restoring optimizer/scheduler/history state.

        Returns (epoch, metrics); pass epoch+1 as train()'s start_epoch to resume.
        """
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if 'scheduler_state_dict' in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.best_val_f1 = checkpoint.get('best_val_f1', 0.0)
        self.best_epoch = checkpoint.get('best_epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        if checkpoint.get('history'):
            self.history = checkpoint['history']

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
        axes[1].plot(self.history['train_f1'], label='Train (frame)')
        axes[1].plot(self.history['val_f1'], label='Val (frame)')
        if any(v > 0 for v in self.history.get('val_landmark_f1', [])):
            axes[1].plot(self.history['val_landmark_f1'], label='Val (landmark)')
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
