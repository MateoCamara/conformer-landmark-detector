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
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from src.utils.config import load_config, create_default_config, get_preset_config, Config
from src.data.dataset import LandmarkDataset, create_train_test_split, collate_fn, save_split
from src.data.augmentation import AudioAugmenter
from src.data.preprocessing import compute_class_weights
from src.models.classifier import create_model
from src.training.trainer import Trainer
from src.training.losses import create_loss


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description='Train acoustic landmark detector')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--preset', type=str, default=None, help='Experiment preset name')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--wandb', action='store_true', help='Enable Weights & Biases logging')
    parser.add_argument('--wandb-project', type=str, default='landmark-detection', help='W&B project name')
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

    # Create train/test split
    print("\nCreating train/test split...")
    train_stems, test_stems = create_train_test_split(
        wav_dir=wav_dir,
        textgrid_dir=textgrid_dir,
        test_ratio=config.data.test_ratio,
        seed=config.seed
    )

    # Apply data filtering if specified
    data_filter = getattr(config.data, 'data_filter', 'all')
    if data_filter == 'vcv_only':
        train_stems = [s for s in train_stems if not s.startswith('ww_')]
        test_stems = [s for s in test_stems if not s.startswith('ww_')]
        print(f"Filtering: VCV syllables only")
    elif data_filter == 'words_only':
        train_stems = [s for s in train_stems if s.startswith('ww_')]
        test_stems = [s for s in test_stems if s.startswith('ww_')]
        print(f"Filtering: Real words only")

    print(f"Train samples: {len(train_stems)}")
    print(f"Test samples: {len(test_stems)}")

    # Save split
    save_split(train_stems, test_stems, output_dir / 'data_split.json')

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
        target_landmarks=target_landmarks,
        feature_type=config.model.feature_type
    )

    test_dataset = LandmarkDataset(
        wav_dir=wav_dir,
        textgrid_dir=textgrid_dir,
        file_list=test_stems,
        max_duration_sec=config.data.max_duration_sec,
        use_soft_labels=config.data.use_soft_labels,
        mel_config=mel_config,
        augmenter=None,
        target_landmarks=target_landmarks,
        feature_type=config.model.feature_type
    )

    # Create dataloaders
    # For non-mel features, use num_workers=0 to avoid loading pretrained models in each worker
    num_workers = config.data.num_workers if config.model.feature_type == "mel" else 0
    if num_workers != config.data.num_workers:
        print(f"Using num_workers=0 for {config.model.feature_type} features (avoids loading model in each worker)")

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True if config.model.feature_type == "mel" else False
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True if config.model.feature_type == "mel" else False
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
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)
        print("Pretrained weights loaded successfully")

        # Optionally freeze encoder
        if getattr(config.training, 'freeze_encoder', False):
            print("Freezing encoder weights")
            for name, param in model.named_parameters():
                if 'encoder' in name:
                    param.requires_grad = False

    # Create optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        betas=(0.9, 0.98)
    )

    # Create scheduler
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-6
    )

    # Create loss function
    loss_fn = create_loss(
        loss_type=config.training.loss_type,
        class_weights=class_weights,
        label_smoothing=config.training.label_smoothing,
        focal_gamma=config.training.focal_gamma
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        device=args.device,
        output_dir=str(project_root / config.output_dir),
        experiment_name=config.experiment_name,
        use_amp=config.training.use_amp,
        gradient_clip=config.training.gradient_clip,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_config=config.to_dict(),
        num_classes=config.model.num_classes
    )

    # Resume from checkpoint if specified
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        start_epoch, _ = trainer.load_checkpoint(args.resume)
        print(f"Resuming from epoch {start_epoch}")

    # Train
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)

    history = trainer.train(
        num_epochs=config.training.epochs,
        early_stopping_patience=config.training.early_stopping_patience,
        save_best=True,
        save_every=10
    )

    # Plot training curves
    trainer.plot_history()

    print("\nTraining complete!")
    print(f"Best model saved to: {output_dir / 'best_model.pt'}")
    print(f"Training history saved to: {output_dir / 'history.json'}")


if __name__ == '__main__':
    main()
