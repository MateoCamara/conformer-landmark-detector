"""
Training script for acoustic landmark detection.

Usage:
    python scripts/train.py                           # Use default config
    python scripts/train.py --config configs/e1.yaml  # Use custom config
    python scripts/train.py --preset e1_mel_single    # Use experiment preset
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import torch
import numpy as np
import random
from torch.optim import AdamW

from src.utils.config import load_config, create_default_config, get_preset_config, Config
from src.data.dataset import (
    LandmarkDataset, create_train_val_test_split, collate_fn,
    collate_fn_with_landmarks, save_split, load_split3
)
from src.data.augmentation import AudioAugmenter, SpecAugment
from src.data.preprocessing import compute_class_weights
from src.models.classifier import create_model
from src.training.trainer import Trainer
from src.training.losses import create_loss
from src.training.schedulers import build_scheduler
from src.utils.seeding import set_seed, WorkerInitFn


def resolve_split(config: Config, project_root: Path, wav_dir: Path, textgrid_dir: Path):
    """
    Load the canonical train/val/test split, creating it once if missing.

    Every experiment reuses the same split file so results are comparable and
    the test set is never used for model selection.
    """
    split_file = getattr(config.data, 'split_file', None)
    if split_file:
        split_path = project_root / split_file
        if split_path.exists():
            train_stems, val_stems, test_stems = load_split3(split_path)
            if val_stems:
                print(f"Loaded split from {split_path}")
                return train_stems, val_stems, test_stems
            print(f"Split file {split_path} has no validation set; regenerating")

    val_ratio = getattr(config.data, 'val_ratio', 0.1)
    train_stems, val_stems, test_stems = create_train_val_test_split(
        wav_dir=wav_dir,
        textgrid_dir=textgrid_dir,
        val_ratio=val_ratio,
        test_ratio=config.data.test_ratio,
        seed=config.seed
    )
    if split_file:
        split_path = project_root / split_file
        split_path.parent.mkdir(parents=True, exist_ok=True)
        save_split(train_stems, test_stems, split_path, val_stems=val_stems)
        print(f"Created split file: {split_path}")
    return train_stems, val_stems, test_stems


def main():
    parser = argparse.ArgumentParser(description='Train acoustic landmark detector')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--preset', type=str, default=None, help='Experiment preset name')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--wandb', action='store_true', help='Enable Weights & Biases logging')
    parser.add_argument('--wandb-project', type=str, default='landmark-detection', help='W&B project name')
    parser.add_argument('--wandb-watch', action='store_true', help='Log parameter histograms to W&B (heavy)')
    args = parser.parse_args()

    # Load configuration
    if args.preset:
        config = get_preset_config(args.preset)
        print(f"Using preset: {args.preset}")
    elif args.config:
        config = load_config(args.config)
        print(f"Loaded config from: {args.config}")
    else:
        config = create_default_config()
        print("Using default configuration")

    # Set seed
    set_seed(config.seed)

    # Print configuration
    print("\n" + "=" * 60)
    print("TRAINING CONFIGURATION")
    print("=" * 60)
    print(f"Experiment: {config.experiment_name}")
    print(f"Model type: {config.model.model_type}")
    print(f"Feature type: {config.model.feature_type}")
    print(f"Device: {args.device}")
    print("-" * 60)

    # Setup paths
    project_root = Path(__file__).parent.parent
    wav_dir = project_root / config.data.wav_dir
    textgrid_dir = project_root / config.data.textgrid_dir
    output_dir = project_root / config.output_dir / config.experiment_name

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    config.save(output_dir / 'config.yaml')

    # Train/val/test split (validation is separate from test; test stays untouched)
    print("\nResolving train/val/test split...")
    train_stems, val_stems, test_stems = resolve_split(config, project_root, wav_dir, textgrid_dir)

    # Apply data filtering if specified
    data_filter = getattr(config.data, 'data_filter', 'all')
    if data_filter == 'vcv_only':
        train_stems = [s for s in train_stems if not s.startswith('ww_')]
        val_stems = [s for s in val_stems if not s.startswith('ww_')]
        test_stems = [s for s in test_stems if not s.startswith('ww_')]
        print("Filtering: VCV syllables only")
    elif data_filter == 'words_only':
        train_stems = [s for s in train_stems if s.startswith('ww_')]
        val_stems = [s for s in val_stems if s.startswith('ww_')]
        test_stems = [s for s in test_stems if s.startswith('ww_')]
        print("Filtering: Real words only")

    print(f"Train samples: {len(train_stems)}")
    print(f"Val samples: {len(val_stems)}")
    print(f"Test samples: {len(test_stems)} (held out, not used during training)")

    # Record the split used by this experiment
    save_split(train_stems, test_stems, output_dir / 'data_split.json', val_stems=val_stems)

    # Create augmenter
    augmenter = None
    if config.augmentation.enabled:
        augmenter = AudioAugmenter(
            sample_rate=config.mel.sample_rate,
            aug_prob=config.augmentation.aug_prob,
            time_stretch_range=tuple(config.augmentation.time_stretch_range),
            pitch_shift_range=tuple(config.augmentation.pitch_shift_range),
            noise_snr_range=tuple(config.augmentation.noise_snr_range),
            gain_range=tuple(config.augmentation.gain_range)
        )
        print("Data augmentation enabled")

    # SpecAugment on mel features (train only)
    spec_augment = None
    if config.augmentation.enabled and getattr(config.augmentation, 'spec_augment', False) \
            and config.model.feature_type == "mel":
        spec_augment = SpecAugment()
        print("SpecAugment enabled")

    # Mel config
    mel_config = {
        'sample_rate': config.mel.sample_rate,
        'n_mels': config.mel.n_mels,
        'n_fft': config.mel.n_fft,
        'hop_length': config.mel.hop_length,
        'f_min': config.mel.f_min,
        'f_max': config.mel.f_max,
        'normalize': config.mel.normalize
    }

    # Get target_landmarks if specified (for per-landmark experiments)
    target_landmarks = getattr(config.data, 'target_landmarks', None)
    if target_landmarks:
        print(f"Target landmarks: {target_landmarks}")

    # Create datasets
    print("\nCreating datasets...")
    print(f"Feature type: {config.model.feature_type}")
    train_dataset = LandmarkDataset(
        wav_dir=wav_dir,
        textgrid_dir=textgrid_dir,
        file_list=train_stems,
        max_duration_sec=config.data.max_duration_sec,
        use_soft_labels=config.data.use_soft_labels,
        mel_config=mel_config,
        augmenter=augmenter,
        spec_augment=spec_augment,
        target_landmarks=target_landmarks,
        feature_type=config.model.feature_type
    )

    val_dataset = LandmarkDataset(
        wav_dir=wav_dir,
        textgrid_dir=textgrid_dir,
        file_list=val_stems,
        max_duration_sec=config.data.max_duration_sec,
        use_soft_labels=config.data.use_soft_labels,
        mel_config=mel_config,
        augmenter=None,
        target_landmarks=target_landmarks,
        feature_type=config.model.feature_type,
        return_landmarks=True  # real annotation times for landmark-level val metrics
    )

    # Create dataloaders
    # For non-mel features, use num_workers=0 to avoid loading pretrained models in each worker
    num_workers = config.data.num_workers if config.model.feature_type == "mel" else 0
    if num_workers != config.data.num_workers:
        print(f"Using num_workers=0 for {config.model.feature_type} features (avoids loading model in each worker)")

    worker_init_fn = WorkerInitFn(config.seed)
    generator = torch.Generator().manual_seed(config.seed)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True if config.model.feature_type == "mel" else False,
        worker_init_fn=worker_init_fn,
        generator=generator
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn_with_landmarks,
        pin_memory=True if config.model.feature_type == "mel" else False,
        worker_init_fn=worker_init_fn
    )

    # Compute class weights
    print("\nComputing class weights...")
    landmark_counts = train_dataset.get_landmark_counts()
    class_weights = compute_class_weights(landmark_counts, config.model.num_classes, target_landmarks)
    print(f"Class weights: {class_weights}")

    # Create model
    print("\nCreating model...")
    model = create_model(
        model_type=config.model.model_type,
        feature_dim=config.model.input_dim,
        d_model=config.model.d_model,
        num_layers=config.model.num_layers,
        num_heads=config.model.num_heads,
        d_ff=config.model.d_ff,
        conv_kernel_size=config.model.conv_kernel_size,
        num_classes=config.model.num_classes,
        dropout=config.model.dropout,
        attention_dropout=config.model.attention_dropout,
        classifier_dropout=config.model.classifier_dropout
    )

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    # Load pretrained checkpoint for finetuning if specified
    pretrained_path = getattr(config.training, 'pretrained_checkpoint', None)
    if pretrained_path:
        print(f"\nLoading pretrained weights from: {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location='cpu', weights_only=False)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(
                f"Pretrained checkpoint has unexpected keys (architecture mismatch): {unexpected}"
            )
        if missing:
            # Only the classification head may legitimately differ (e.g. num_classes change)
            non_head = [k for k in missing if not k.startswith(('classifier', 'head'))]
            if non_head:
                raise RuntimeError(
                    f"Pretrained checkpoint is missing non-head keys: {non_head}"
                )
            print(f"Note: head keys initialized fresh: {missing}")
        print("Pretrained weights loaded successfully")

        # Optionally freeze encoder
        if getattr(config.training, 'freeze_encoder', False):
            print("Freezing encoder weights")
            for name, param in model.named_parameters():
                if 'encoder' in name:
                    param.requires_grad = False

    # Create optimizer
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        betas=(0.9, 0.98)
    )

    # Scheduler: linear warmup + single-cycle cosine, stepped per batch
    steps_per_epoch = max(1, len(train_loader))
    total_steps = config.training.epochs * steps_per_epoch
    warmup_steps = getattr(config.training, 'warmup_epochs', 0) * steps_per_epoch
    scheduler = build_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=1e-6 / config.training.learning_rate
    )

    # Create loss function
    loss_fn = create_loss(
        loss_type=config.training.loss_type,
        class_weights=class_weights,
        label_smoothing=config.training.label_smoothing,
        focal_gamma=config.training.focal_gamma
    )

    # Class names for metrics (binary experiments get their target's name)
    class_names = None
    if target_landmarks:
        class_names = ['background', '+'.join(target_landmarks)]

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        scheduler_step='batch',
        loss_fn=loss_fn,
        device=args.device,
        output_dir=str(project_root / config.output_dir),
        experiment_name=config.experiment_name,
        use_amp=config.training.use_amp,
        gradient_clip=config.training.gradient_clip,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_config=config.to_dict(),
        wandb_watch=args.wandb_watch,
        num_classes=config.model.num_classes,
        class_names=class_names,
        frame_shift_ms=train_dataset.frame_shift_ms,
        config=config.to_dict()
    )

    # Resume from checkpoint if specified
    start_epoch = 1
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        last_epoch, _ = trainer.load_checkpoint(args.resume)
        start_epoch = last_epoch + 1
        print(f"Resuming at epoch {start_epoch}")

    # Train
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)

    history = trainer.train(
        num_epochs=config.training.epochs,
        early_stopping_patience=config.training.early_stopping_patience,
        save_best=True,
        save_every=10,
        start_epoch=start_epoch
    )

    # Plot training curves
    trainer.plot_history()

    print("\nTraining complete!")
    print(f"Best model saved to: {output_dir / 'best_model.pt'}")
    print(f"Training history saved to: {output_dir / 'history.json'}")


if __name__ == '__main__':
    main()


