"""
Configuration management for acoustic landmark detection.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field, asdict


@dataclass
class DataConfig:
    """Data configuration."""
    wav_dir: str = "dataset/wav"
    textgrid_dir: str = "dataset/textGrid"
    max_duration_sec: float = 2.0
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    # Canonical split file (created on first run, then reused so every
    # experiment sees the exact same train/val/test partition)
    split_file: Optional[str] = "configs/real_split_seed42.json"
    num_workers: int = 4
    use_soft_labels: bool = True
    # For per-landmark training: list of landmarks to include (None = all)
    target_landmarks: Optional[list] = None
    # Data filtering: 'all', 'vcv_only', 'words_only'
    data_filter: str = 'all'
    # Synthetic pretraining (scripts/pretrain_synthetic.py)
    synthetic_index_dir: str = "data/synthetic_mel"
    synthetic_sources: Optional[list] = None  # e.g. ['pt', 'vtl']; None = both
    val_max_samples: Optional[int] = None  # cap synthetic val size for speed


@dataclass
class MelConfig:
    """Mel-spectrogram configuration."""
    sample_rate: int = 16000
    n_mels: int = 80
    n_fft: int = 400
    hop_length: int = 160
    f_min: float = 0.0
    f_max: float = 8000.0
    normalize: bool = True


@dataclass
class AugmentationConfig:
    """Data augmentation configuration."""
    enabled: bool = True
    aug_prob: float = 0.8
    time_stretch_range: tuple = (0.9, 1.1)
    pitch_shift_range: tuple = (-2, 2)
    noise_snr_range: tuple = (20, 40)
    gain_range: tuple = (-6, 6)
    spec_augment: bool = True


@dataclass
class ModelConfig:
    """Model configuration."""
    model_type: str = "single"  # "single" or "per_category"
    feature_type: str = "mel"   # "mel", "wav2vec2", "hubert", "hybrid"
    input_dim: int = 80
    d_model: int = 256
    num_layers: int = 12
    num_heads: int = 4
    d_ff: int = 1024
    conv_kernel_size: int = 31
    num_classes: int = 9
    dropout: float = 0.1
    attention_dropout: float = 0.1
    classifier_dropout: float = 0.3


@dataclass
class TrainingConfig:
    """Training configuration."""
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_epochs: int = 5
    # If set, overrides warmup_epochs with an explicit step count
    warmup_steps: Optional[int] = None
    gradient_clip: float = 1.0
    early_stopping_patience: int = 15
    use_amp: bool = True
    loss_type: str = "weighted_ce"  # "weighted_ce", "focal", "dice", "ce"
    label_smoothing: float = 0.1
    focal_gamma: float = 2.0
    # For finetuning: path to pretrained checkpoint
    pretrained_checkpoint: Optional[str] = None
    # Freeze encoder during finetuning
    freeze_encoder: bool = False


@dataclass
class Config:
    """Main configuration."""
    experiment_name: str = "landmark_detector"
    seed: int = 42
    output_dir: str = "outputs"

    data: DataConfig = field(default_factory=DataConfig)
    mel: MelConfig = field(default_factory=MelConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def save(self, filepath: str):
        """Save configuration to YAML file."""
        def convert_tuples(obj):
            """Recursively convert tuples to lists for YAML compatibility."""
            if isinstance(obj, dict):
                return {k: convert_tuples(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_tuples(item) for item in obj]
            return obj

        with open(filepath, 'w') as f:
            yaml.dump(convert_tuples(self.to_dict()), f, default_flow_style=False)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Config':
        """Create config from dictionary."""
        return cls(
            experiment_name=d.get('experiment_name', 'landmark_detector'),
            seed=d.get('seed', 42),
            output_dir=d.get('output_dir', 'outputs'),
            data=DataConfig(**d.get('data', {})),
            mel=MelConfig(**d.get('mel', {})),
            augmentation=AugmentationConfig(**d.get('augmentation', {})),
            model=ModelConfig(**d.get('model', {})),
            training=TrainingConfig(**d.get('training', {}))
        )


def load_config(filepath: str) -> Config:
    """Load configuration from YAML file."""
    with open(filepath, 'r') as f:
        d = yaml.safe_load(f)
    return Config.from_dict(d)


def create_default_config() -> Config:
    """Create default configuration."""
    return Config()


# Experiment presets
EXPERIMENT_PRESETS = {
    'e1_mel_single': {
        'experiment_name': 'E1_mel_single',
        'model': {
            'model_type': 'single',
            'feature_type': 'mel',
            'input_dim': 80
        }
    },
    'e2_mel_per_category': {
        'experiment_name': 'E2_mel_per_category',
        'model': {
            'model_type': 'per_category',
            'feature_type': 'mel',
            'input_dim': 80,
            'd_model': 128,
            'num_layers': 6
        }
    },
    'e3_wav2vec2_single': {
        'experiment_name': 'E3_wav2vec2_single',
        'model': {
            'model_type': 'single',
            'feature_type': 'wav2vec2',
            'input_dim': 768
        }
    },
    'e4_hubert_single': {
        'experiment_name': 'E4_hubert_single',
        'model': {
            'model_type': 'single',
            'feature_type': 'hubert',
            'input_dim': 768
        }
    },
    'e5_hybrid_single': {
        'experiment_name': 'E5_hybrid_single',
        'model': {
            'model_type': 'single',
            'feature_type': 'hybrid',
            'input_dim': 848  # 80 mel + 768 wav2vec2
        }
    }
}


def get_preset_config(preset_name: str) -> Config:
    """Get a preset configuration."""
    if preset_name not in EXPERIMENT_PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}. Available: {list(EXPERIMENT_PRESETS.keys())}")

    config = create_default_config()
    preset = EXPERIMENT_PRESETS[preset_name]

    # Update config with preset values
    config.experiment_name = preset.get('experiment_name', config.experiment_name)

    if 'model' in preset:
        for k, v in preset['model'].items():
            setattr(config.model, k, v)

    if 'training' in preset:
        for k, v in preset['training'].items():
            setattr(config.training, k, v)

    return config


if __name__ == '__main__':
    # Test configuration
    print("Testing configuration...")

    # Create default config
    config = create_default_config()
    print("\nDefault config:")
    print(f"  Experiment: {config.experiment_name}")
    print(f"  Model type: {config.model.model_type}")
    print(f"  Feature type: {config.model.feature_type}")
    print(f"  Batch size: {config.training.batch_size}")

    # Save and load
    config.save('configs/test_config.yaml')
    loaded = load_config('configs/test_config.yaml')
    print(f"\nLoaded config experiment: {loaded.experiment_name}")

    # Test presets
    print("\nAvailable presets:")
    for name in EXPERIMENT_PRESETS:
        preset_config = get_preset_config(name)
        print(f"  {name}: {preset_config.model.feature_type}, {preset_config.model.model_type}")
