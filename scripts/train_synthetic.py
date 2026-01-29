"""
Training script for pretraining on Pink Trombone synthetic data.

This script trains on the synthetic dataset from Hugging Face:
mcamara/all-words-in-english-with-pink-trombone

Usage:
    python scripts/train_synthetic.py --epochs 50 --wandb
    python scripts/train_synthetic.py --config configs/pretrain_synthetic.yaml
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import torch
import numpy as np
import random
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from src.utils.config import load_config, create_default_config, Config
from src.data.hf_dataset import PinkTromboneDataset, collate_fn_hf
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
    parser = argparse.ArgumentParser(description='Pretrain on Pink Trombone synthetic data')
    parser.add_argument('--config', type=str, default=None, help='Path to config file')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--wandb', action='store_true', help='Enable W&B logging')
    parser.add_argument('--wandb-project', type=str, default='landmark-detection', help='W&B project')
    parser.add_argument('--experiment-name', type=str, default='pretrain_synthetic', help='Experiment name')
    parser.add_argument('--cache-dir', type=str, default=None, help='HuggingFace cache directory')
    parser.add_argument('--num-workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()

    # Load or create config
    if args.config:
        config = load_config(args.config)
        print(f"Loaded config from: {args.config}")
    else:
        config = create_default_config()
        # Override with command line args
        config.experiment_name = args.experiment_name
        config.training.epochs = args.epochs
        config.training.batch_size = args.batch_size
        config.training.learning_rate = args.lr
        print("Using default configuration with command line overrides")

    # Set seed
    set_seed(config.seed)

    # Print configuration
    print("\n" + "=" * 60)
    print("PRETRAINING ON PINK TROMBONE SYNTHETIC DATA")
    print("=" * 60)
    print(f"Experiment: {config.experiment_name}")
    print(f"Device: {args.device}")
    print(f"Batch size: {config.training.batch_size}")
    print(f"Epochs: {config.training.epochs}")
    print(f"Learning rate: {config.training.learning_rate}")
    print("-" * 60)

    # Setup paths
    project_root = Path(__file__).parent.parent
    output_dir = project_root / config.output_dir / config.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    config.save(output_dir / 'config.yaml')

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

    # Create augmenter (optional for synthetic data, but can help)
    augmenter = None
    if config.augmentation.enabled:
        augmenter = AudioAugmenter(
            sample_rate=config.mel.sample_rate,
            aug_prob=config.augmentation.aug_prob * 0.5,  # Reduce augmentation for synthetic
            time_stretch_range=tuple(config.augmentation.time_stretch_range),
            pitch_shift_range=tuple(config.augmentation.pitch_shift_range),
            noise_snr_range=tuple(config.augmentation.noise_snr_range),
            gain_range=tuple(config.augmentation.gain_range)
        )
        print("Data augmentation enabled (reduced probability for synthetic)")

    # Create datasets
    print("\nLoading Pink Trombone dataset from Hugging Face...")
    train_dataset = PinkTromboneDataset(
        split='train',
        target_sample_rate=config.mel.sample_rate,
        max_duration_sec=config.data.max_duration_sec,
        use_soft_labels=config.data.use_soft_labels,
        mel_config=mel_config,
        augmenter=augmenter,
        cache_dir=args.cache_dir
    )

    val_dataset = PinkTromboneDataset(
        split='val',
        target_sample_rate=config.mel.sample_rate,
        max_duration_sec=config.data.max_duration_sec,
        use_soft_labels=config.data.use_soft_labels,
        mel_config=mel_config,
        augmenter=None,
        cache_dir=args.cache_dir
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn_hf,
        pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn_hf,
        pin_memory=True
    )

    # Compute class weights
    print("\nComputing class weights...")
    landmark_counts = train_dataset.get_landmark_counts()
    class_weights = compute_class_weights(landmark_counts, config.model.num_classes)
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

    # Create optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        betas=(0.9, 0.98)
    )

    # Create scheduler - more aggressive for larger dataset
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=5,  # Shorter cycles for large dataset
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
        val_loader=val_loader,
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
    print("STARTING PRETRAINING")
    print("=" * 60)

    history = trainer.train(
        num_epochs=config.training.epochs,
        early_stopping_patience=config.training.early_stopping_patience,
        save_best=True,
        save_every=10
    )

    # Plot training curves
    trainer.plot_history()

    print("\nPretraining complete!")
    print(f"Best model saved to: {output_dir / 'best_model.pt'}")
    print(f"Use this checkpoint for finetuning on real data:")
    print(f"  python scripts/train.py --config <config> --resume {output_dir / 'best_model.pt'}")


if __name__ == '__main__':
    main()
