"""
Pretraining on synthetic landmark data (Pink Trombone + VTL).

Requires precomputed features:
    python scripts/precompute_synthetic_features.py --source all

Then:
    python scripts/pretrain_synthetic.py --config configs/pretrain_synthetic.yaml
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json
import random

import numpy as np
import torch
from torch.optim import AdamW

from src.utils.config import load_config
from src.data.synthetic_dataset import (
    PrecomputedMelDataset, collate_synthetic, compute_frame_class_weights
)
from src.data.augmentation import SpecAugment
from src.models.classifier import create_model
from src.training.trainer import Trainer
from src.training.losses import create_loss
from src.training.schedulers import build_scheduler
from src.utils.seeding import set_seed, WorkerInitFn


def main():
    parser = argparse.ArgumentParser(description='Pretrain on synthetic landmark data')
    parser.add_argument('--config', type=str, default='configs/pretrain_synthetic.yaml')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume', type=str, default=None, help='Checkpoint to resume from')
    parser.add_argument('--wandb', action='store_true', help='Enable W&B logging')
    parser.add_argument('--wandb-project', type=str, default='landmark-detection')
    args = parser.parse_args()

    config = load_config(args.config)
    print(f"Loaded config from: {args.config}")
    set_seed(config.seed)

    project_root = Path(__file__).parent.parent
    index_dir = project_root / config.data.synthetic_index_dir
    output_dir = project_root / config.output_dir / config.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    config.save(output_dir / 'config.yaml')

    sources = tuple(config.data.synthetic_sources or ('pt', 'vtl'))

    print("\n" + "=" * 60)
    print("SYNTHETIC PRETRAINING")
    print("=" * 60)
    print(f"Experiment: {config.experiment_name}")
    print(f"Index dir: {index_dir}")
    print(f"Sources: {sources}")
    print(f"Device: {args.device}")
    print("-" * 60)

    # SpecAugment is the only augmentation on precomputed mel
    spec_augment = None
    if config.augmentation.enabled and getattr(config.augmentation, 'spec_augment', False):
        spec_augment = SpecAugment()
        print("SpecAugment enabled")

    max_frames = int(config.data.max_duration_sec * 1000 / 10)  # 10 ms frames

    print("\nLoading precomputed synthetic datasets...")
    train_dataset = PrecomputedMelDataset(
        index_dir=str(index_dir),
        split='train',
        sources=sources,
        use_soft_labels=config.data.use_soft_labels,
        spec_augment=spec_augment,
        max_frames=max_frames,
        seed=config.seed
    )
    val_dataset = PrecomputedMelDataset(
        index_dir=str(index_dir),
        split='val',
        sources=sources,
        use_soft_labels=config.data.use_soft_labels,
        spec_augment=None,
        max_frames=max_frames,
        max_samples=getattr(config.data, 'val_max_samples', None),
        return_landmarks=True,
        seed=config.seed
    )
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    worker_init_fn = WorkerInitFn(config.seed)
    generator = torch.Generator().manual_seed(config.seed)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        collate_fn=collate_synthetic,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
        generator=generator,
        persistent_workers=config.data.num_workers > 0
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        collate_fn=collate_synthetic,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
        persistent_workers=config.data.num_workers > 0
    )

    # Frame-scale class weights from the exact precompute statistics
    with open(index_dir / 'stats.json', encoding='utf-8') as f:
        stats = json.load(f)
    class_weights = compute_frame_class_weights(
        stats, split='train', num_classes=config.model.num_classes
    )
    print(f"Class weights: {class_weights}")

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
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        betas=(0.9, 0.98)
    )

    steps_per_epoch = max(1, len(train_loader))
    total_steps = config.training.epochs * steps_per_epoch
    warmup_steps = getattr(config.training, 'warmup_steps', None)
    if warmup_steps is None:
        warmup_steps = getattr(config.training, 'warmup_epochs', 0) * steps_per_epoch
    scheduler = build_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=1e-5 / config.training.learning_rate
    )
    print(f"Steps/epoch: {steps_per_epoch}, total steps: {total_steps}, warmup: {warmup_steps}")

    loss_fn = create_loss(
        loss_type=config.training.loss_type,
        class_weights=class_weights,
        label_smoothing=config.training.label_smoothing,
        focal_gamma=config.training.focal_gamma
    )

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
        num_classes=config.model.num_classes,
        frame_shift_ms=10.0,
        config=config.to_dict()
    )

    start_epoch = 1
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        last_epoch, _ = trainer.load_checkpoint(args.resume)
        start_epoch = last_epoch + 1
        print(f"Resuming at epoch {start_epoch}")

    print("\n" + "=" * 60)
    print("STARTING PRETRAINING")
    print("=" * 60)

    trainer.train(
        num_epochs=config.training.epochs,
        early_stopping_patience=config.training.early_stopping_patience,
        save_best=True,
        save_every=1,
        start_epoch=start_epoch
    )

    trainer.plot_history()

    print("\nPretraining complete!")
    print(f"Best model: {output_dir / 'best_model.pt'}")
    print("Fine-tune on real data with:")
    print("  python scripts/train.py --config configs/finetune_real.yaml")


if __name__ == '__main__':
    main()
