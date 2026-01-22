"""
Experiment runner for acoustic landmark detection paper.

Runs all ablation studies and model variants:
- Architecture: Single multi-class vs Per-category vs Per-landmark
- Features: Mel vs Wav2Vec2 vs HuBERT vs Hybrid
- Training: With/without augmentation, different losses, soft/hard labels
- Data: VCV-only, Words-only, Combined, Synthetic pretraining + finetuning

Usage:
    python scripts/run_experiments.py --experiment all
    python scripts/run_experiments.py --experiment architecture
    python scripts/run_experiments.py --experiment per_landmark
    python scripts/run_experiments.py --experiment features
    python scripts/run_experiments.py --experiment ablations
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import subprocess
import json
from datetime import datetime


# ============================================================================
# EXPERIMENT DEFINITIONS
# ============================================================================

EXPERIMENTS = {
    # Architecture comparison
    'E1_single_multiclass': {
        'description': 'Single model, all 9 classes (baseline)',
        'config': {
            'experiment_name': 'E1_single_multiclass',
            'model': {'model_type': 'single', 'num_classes': 9}
        }
    },
    'E2_per_category': {
        'description': 'Per-category models (V, G, S, F, N)',
        'config': {
            'experiment_name': 'E2_per_category',
            'model': {'model_type': 'per_category'}
        }
    },

    # Per-landmark models (8 binary classifiers)
    'E3_landmark_V': {
        'description': 'Binary model for Vowels only',
        'config': {
            'experiment_name': 'E3_landmark_V',
            'model': {'model_type': 'single', 'num_classes': 2},
            'data': {'target_landmarks': ['V']}
        }
    },
    'E3_landmark_G': {
        'description': 'Binary model for Glides only',
        'config': {
            'experiment_name': 'E3_landmark_G',
            'model': {'model_type': 'single', 'num_classes': 2},
            'data': {'target_landmarks': ['G']}
        }
    },
    'E3_landmark_Sc': {
        'description': 'Binary model for Stop closure only',
        'config': {
            'experiment_name': 'E3_landmark_Sc',
            'model': {'model_type': 'single', 'num_classes': 2},
            'data': {'target_landmarks': ['Sc']}
        }
    },
    'E3_landmark_Sr': {
        'description': 'Binary model for Stop release only',
        'config': {
            'experiment_name': 'E3_landmark_Sr',
            'model': {'model_type': 'single', 'num_classes': 2},
            'data': {'target_landmarks': ['Sr']}
        }
    },
    'E3_landmark_Fc': {
        'description': 'Binary model for Fricative closure only',
        'config': {
            'experiment_name': 'E3_landmark_Fc',
            'model': {'model_type': 'single', 'num_classes': 2},
            'data': {'target_landmarks': ['Fc']}
        }
    },
    'E3_landmark_Fr': {
        'description': 'Binary model for Fricative release only',
        'config': {
            'experiment_name': 'E3_landmark_Fr',
            'model': {'model_type': 'single', 'num_classes': 2},
            'data': {'target_landmarks': ['Fr']}
        }
    },
    'E3_landmark_Nc': {
        'description': 'Binary model for Nasal closure only',
        'config': {
            'experiment_name': 'E3_landmark_Nc',
            'model': {'model_type': 'single', 'num_classes': 2},
            'data': {'target_landmarks': ['Nc']}
        }
    },
    'E3_landmark_Nr': {
        'description': 'Binary model for Nasal release only',
        'config': {
            'experiment_name': 'E3_landmark_Nr',
            'model': {'model_type': 'single', 'num_classes': 2},
            'data': {'target_landmarks': ['Nr']}
        }
    },

    # Feature comparison
    'E4_wav2vec2': {
        'description': 'Wav2Vec2 features instead of mel',
        'config': {
            'experiment_name': 'E4_wav2vec2',
            'model': {'feature_type': 'wav2vec2', 'input_dim': 768}
        }
    },
    'E5_hubert': {
        'description': 'HuBERT features instead of mel',
        'config': {
            'experiment_name': 'E5_hubert',
            'model': {'feature_type': 'hubert', 'input_dim': 768}
        }
    },
    'E6_hybrid_mel_wav2vec2': {
        'description': 'Hybrid: Mel + Wav2Vec2 concatenated',
        'config': {
            'experiment_name': 'E6_hybrid',
            'model': {'feature_type': 'hybrid', 'input_dim': 848}
        }
    },

    # Training ablations
    'E7_no_augmentation': {
        'description': 'Without data augmentation',
        'config': {
            'experiment_name': 'E7_no_aug',
            'augmentation': {'enabled': False}
        }
    },
    'E8_focal_loss': {
        'description': 'Focal loss instead of weighted CE',
        'config': {
            'experiment_name': 'E8_focal',
            'training': {'loss_type': 'focal', 'focal_gamma': 2.0}
        }
    },
    'E9_hard_labels': {
        'description': 'Hard labels instead of soft Gaussian labels',
        'config': {
            'experiment_name': 'E9_hard_labels',
            'data': {'use_soft_labels': False}
        }
    },
    'E10_no_class_weights': {
        'description': 'Without class weighting',
        'config': {
            'experiment_name': 'E10_no_weights',
            'training': {'loss_type': 'ce'}  # Plain CE without weights
        }
    },

    # Model size ablations
    'E11_small_model': {
        'description': 'Smaller model (6 layers, d=128)',
        'config': {
            'experiment_name': 'E11_small',
            'model': {'d_model': 128, 'num_layers': 6, 'd_ff': 512}
        }
    },
    'E12_large_model': {
        'description': 'Larger model (18 layers, d=384)',
        'config': {
            'experiment_name': 'E12_large',
            'model': {'d_model': 384, 'num_layers': 18, 'd_ff': 1536}
        }
    },

    # Data ablations
    'E13_vcv_only': {
        'description': 'Train on VCV syllables only',
        'config': {
            'experiment_name': 'E13_vcv_only',
            'data': {'data_filter': 'vcv_only'}
        }
    },
    'E14_words_only': {
        'description': 'Train on real words only',
        'config': {
            'experiment_name': 'E14_words_only',
            'data': {'data_filter': 'words_only'}
        }
    },

    # Pretraining + Finetuning (Pink Trombone synthetic → real data)
    'E15_pretrain_synthetic': {
        'description': 'Pretrain on Pink Trombone synthetic data (HuggingFace)',
        'script': 'train_synthetic.py',  # Use dedicated synthetic training script
        'config_file': 'configs/pretrain_synthetic.yaml',
        'config': {
            'experiment_name': 'E15_pretrain_synthetic',
        }
    },
    'E16_finetune_real': {
        'description': 'Finetune pretrained model on real data',
        'config': {
            'experiment_name': 'E16_finetune_real',
            'training': {'pretrained_checkpoint': 'outputs/E15_pretrain_synthetic/best_model.pt',
                        'learning_rate': 1e-5,  # Lower LR for finetuning
                        'epochs': 50}
        }
    },
}

# Experiment groups for convenience
EXPERIMENT_GROUPS = {
    'architecture': ['E1_single_multiclass', 'E2_per_category'],
    'per_landmark': [f'E3_landmark_{lm}' for lm in ['V', 'G', 'Sc', 'Sr', 'Fc', 'Fr', 'Nc', 'Nr']],
    'features': ['E1_single_multiclass', 'E4_wav2vec2', 'E5_hubert', 'E6_hybrid_mel_wav2vec2'],
    'ablations': ['E1_single_multiclass', 'E7_no_augmentation', 'E8_focal_loss',
                  'E9_hard_labels', 'E10_no_class_weights'],
    'model_size': ['E11_small_model', 'E1_single_multiclass', 'E12_large_model'],
    'data_source': ['E1_single_multiclass', 'E13_vcv_only', 'E14_words_only'],
    'pretraining': ['E15_pretrain_synthetic', 'E16_finetune_real'],
    'all': list(EXPERIMENTS.keys())
}


def create_config_file(experiment_name: str, config_overrides: dict, output_dir: Path) -> Path:
    """Create a config file for an experiment."""
    from src.utils.config import create_default_config

    config = create_default_config()

    # Apply overrides
    for section, values in config_overrides.items():
        if section in ['experiment_name', 'seed', 'output_dir']:
            setattr(config, section, values)
        elif hasattr(config, section):
            section_obj = getattr(config, section)
            for key, value in values.items():
                if hasattr(section_obj, key):
                    setattr(section_obj, key, value)

    # Save config
    config_path = output_dir / f'{experiment_name}.yaml'
    config.save(str(config_path))

    return config_path


def run_experiment(experiment_name: str, device: str = 'cuda', dry_run: bool = False,
                   use_wandb: bool = False, wandb_project: str = 'landmark-detection'):
    """Run a single experiment."""
    if experiment_name not in EXPERIMENTS:
        print(f"Unknown experiment: {experiment_name}")
        return False

    exp = EXPERIMENTS[experiment_name]
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {experiment_name}")
    print(f"Description: {exp['description']}")
    print(f"{'='*60}")

    # Determine which script and config to use
    script = exp.get('script', 'train.py')

    # Check if experiment has a predefined config file
    if 'config_file' in exp:
        config_path = Path(exp['config_file'])
        print(f"Using predefined config: {config_path}")
    else:
        # Create config from overrides
        config_dir = Path('configs/experiments')
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = create_config_file(experiment_name, exp['config'], config_dir)
        print(f"Config saved to: {config_path}")

    if dry_run:
        print("[DRY RUN] Would run training with this config")
        return True

    # Run training
    cmd = ['python', f'scripts/{script}', '--config', str(config_path), '--device', device]
    if use_wandb:
        cmd.extend(['--wandb', '--wandb-project', wandb_project])
    print(f"Running: {' '.join(cmd)}")

    result = subprocess.run(cmd, cwd=Path(__file__).parent.parent)

    return result.returncode == 0


def run_experiment_group(group_name: str, device: str = 'cuda', dry_run: bool = False,
                         use_wandb: bool = False, wandb_project: str = 'landmark-detection'):
    """Run a group of experiments."""
    if group_name not in EXPERIMENT_GROUPS:
        print(f"Unknown group: {group_name}")
        print(f"Available groups: {list(EXPERIMENT_GROUPS.keys())}")
        return

    experiments = EXPERIMENT_GROUPS[group_name]
    print(f"\n{'#'*60}")
    print(f"RUNNING EXPERIMENT GROUP: {group_name}")
    print(f"Experiments: {len(experiments)}")
    print(f"{'#'*60}")

    results = {}
    for exp_name in experiments:
        success = run_experiment(exp_name, device, dry_run, use_wandb, wandb_project)
        results[exp_name] = 'SUCCESS' if success else 'FAILED'

    # Summary
    print(f"\n{'='*60}")
    print("EXPERIMENT GROUP SUMMARY")
    print(f"{'='*60}")
    for exp_name, status in results.items():
        print(f"  {exp_name}: {status}")

    # Save results
    results_file = Path('outputs') / f'experiment_results_{group_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_file}")


def list_experiments():
    """List all available experiments."""
    print("\n" + "="*60)
    print("AVAILABLE EXPERIMENTS")
    print("="*60)

    for name, exp in EXPERIMENTS.items():
        print(f"\n{name}:")
        print(f"  {exp['description']}")

    print("\n" + "="*60)
    print("EXPERIMENT GROUPS")
    print("="*60)

    for group, exps in EXPERIMENT_GROUPS.items():
        print(f"\n{group}: ({len(exps)} experiments)")
        for exp in exps:
            print(f"  - {exp}")


def main():
    parser = argparse.ArgumentParser(description='Run landmark detection experiments')
    parser.add_argument('--experiment', type=str, default=None,
                        help='Single experiment name or group name')
    parser.add_argument('--list', action='store_true', help='List all experiments')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')
    parser.add_argument('--dry-run', action='store_true', help='Only create configs, do not train')
    parser.add_argument('--wandb', action='store_true', help='Enable W&B logging')
    parser.add_argument('--wandb-project', type=str, default='landmark-detection', help='W&B project name')
    args = parser.parse_args()

    if args.list:
        list_experiments()
        return

    if args.experiment is None:
        print("Please specify --experiment <name> or --list")
        return

    # Check if it's a group or single experiment
    if args.experiment in EXPERIMENT_GROUPS:
        run_experiment_group(args.experiment, args.device, args.dry_run,
                            args.wandb, args.wandb_project)
    elif args.experiment in EXPERIMENTS:
        run_experiment(args.experiment, args.device, args.dry_run,
                      args.wandb, args.wandb_project)
    else:
        print(f"Unknown experiment or group: {args.experiment}")
        print("Use --list to see available options")


if __name__ == '__main__':
    main()
