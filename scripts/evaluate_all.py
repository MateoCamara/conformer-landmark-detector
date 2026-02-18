"""
Multi-experiment evaluation for landmark detection paper.

Loads each experiment's config + best_model.pt, runs inference on test set,
computes landmark-level F1 at {10, 20, 30}ms tolerance.
Saves per-experiment landmark_eval.json.

Usage:
    python scripts/evaluate_all.py
    python scripts/evaluate_all.py --experiments E1_single_multiclass E8_focal
    python scripts/evaluate_all.py --device cpu
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
from tqdm import tqdm

from src.utils.config import load_config
from src.data.dataset import LandmarkDataset, load_split
from src.data.textgrid_parser import LANDMARK_TO_IDX, IDX_TO_LANDMARK
from src.models.classifier import create_model, PerCategoryModels
from src.evaluation.post_processing import extract_landmarks_from_probs

LANDMARK_NAMES = ['bg', 'V', 'G', 'Sc', 'Sr', 'Fc', 'Fr', 'Nc', 'Nr']

# All experiments to evaluate
ALL_EXPERIMENTS = [
    'E1_single_multiclass',
    'E2_per_category',
    'E4_wav2vec2',
    'E5_hubert',
    'E6_hybrid',
    'E7_no_aug',
    'E8_focal',
    'E9_hard_labels',
    'E10_no_weights',
    'E11_small',
    'E12_large',
    'E13_vcv_only',
    'E14_words_only',
    'E15_pretrain_synthetic',
    'E16_finetune_real',
]


def load_experiment_model(exp_dir, config, device='cuda'):
    """Load model from experiment checkpoint."""
    checkpoint_path = exp_dir / 'best_model.pt'
    if not checkpoint_path.exists():
        # Handle chunked files (E16)
        chunked = list(exp_dir.glob('best_model.pt-chunking-*'))
        if chunked:
            print(f"  Warning: chunked checkpoint found, skipping {exp_dir.name}")
            return None, None
        return None, None

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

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
        classifier_dropout=config.model.classifier_dropout,
    )

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model, checkpoint.get('metrics', {})


def run_inference(model, dataset, config, device='cuda'):
    """Run inference on dataset, returning per-sample results."""
    results = []
    is_per_category = config.model.model_type == 'per_category'

    # Determine frame shift based on feature type
    feature_type = config.model.feature_type
    if feature_type in ('wav2vec2', 'hubert'):
        frame_shift_ms = 20.0
    else:
        # mel and hybrid use mel's frame shift (10ms with hop_length=160 at 16kHz)
        frame_shift_ms = config.mel.hop_length / config.mel.sample_rate * 1000

    for idx in tqdm(range(len(dataset)), desc="  Inference", leave=False):
        features, labels, metadata = dataset[idx]
        features_batch = features.unsqueeze(0).to(device)

        with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device == 'cuda')):
            output = model(features_batch)

            if is_per_category:
                # Merge per-category predictions
                cat_probs = {k: F.softmax(v, dim=-1) for k, v in output.items()}
                probs, _ = model.merge_predictions(cat_probs)
            else:
                probs = F.softmax(output, dim=-1)

        probs = probs.squeeze(0).cpu()

        # Extract predicted landmarks with fixed threshold for fair comparison
        pred_landmarks = extract_landmarks_from_probs(
            probs.unsqueeze(0),
            frame_shift_ms=frame_shift_ms,
            threshold=0.5,
            min_distance_frames=3,
            prominence=0.2,
        )[0]

        results.append({
            'file_stem': metadata['file_stem'],
            'probs': probs.numpy(),
            'pred_landmarks': pred_landmarks,
            'true_landmarks': metadata['landmarks'],
            'num_frames': metadata['num_frames'],
        })

    return results


def compute_metrics_at_tolerance(results, tolerance_ms):
    """Compute per-class P/R/F1 at given tolerance."""
    tol_sec = tolerance_ms / 1000.0
    stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})

    for r in results:
        pred_lms = r['pred_landmarks']
        true_lms = r['true_landmarks']
        matched_true = set()

        for pred_time, pred_cls, conf in pred_lms:
            cls_name = IDX_TO_LANDMARK.get(pred_cls, 'unknown')
            if cls_name == 'background':
                continue

            best_match = None
            best_dist = float('inf')

            for i, (true_time, true_cls) in enumerate(true_lms):
                if true_cls != pred_cls or i in matched_true:
                    continue
                dist = abs(pred_time - true_time)
                if dist <= tol_sec and dist < best_dist:
                    best_match = i
                    best_dist = dist

            if best_match is not None:
                stats[cls_name]['tp'] += 1
                matched_true.add(best_match)
            else:
                stats[cls_name]['fp'] += 1

        for i, (true_time, true_cls) in enumerate(true_lms):
            cls_name = IDX_TO_LANDMARK.get(true_cls, 'unknown')
            if cls_name != 'background' and i not in matched_true:
                stats[cls_name]['fn'] += 1

    # Compute metrics
    metrics = {}
    f1_scores = []
    for cls_name in LANDMARK_NAMES[1:]:
        tp = stats[cls_name]['tp']
        fp = stats[cls_name]['fp']
        fn = stats[cls_name]['fn']

        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0

        metrics[cls_name] = {'precision': p, 'recall': r, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn}
        f1_scores.append(f1)

    # Macro averages
    metrics['macro_avg'] = {
        'precision': np.mean([metrics[c]['precision'] for c in LANDMARK_NAMES[1:]]),
        'recall': np.mean([metrics[c]['recall'] for c in LANDMARK_NAMES[1:]]),
        'f1': np.mean(f1_scores),
    }

    # Micro averages
    total_tp = sum(stats[c]['tp'] for c in LANDMARK_NAMES[1:])
    total_fp = sum(stats[c]['fp'] for c in LANDMARK_NAMES[1:])
    total_fn = sum(stats[c]['fn'] for c in LANDMARK_NAMES[1:])
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0
    metrics['micro_avg'] = {'precision': micro_p, 'recall': micro_r, 'f1': micro_f1}

    return metrics


def evaluate_experiment(exp_name, project_root, device='cuda'):
    """Evaluate a single experiment."""
    exp_dir = project_root / 'outputs' / exp_name
    config_path = exp_dir / 'config.yaml'
    split_path = exp_dir / 'data_split.json'

    if not config_path.exists():
        print(f"  Skipping {exp_name}: no config.yaml")
        return None

    config = load_config(str(config_path))

    # Skip E3 per-landmark binary experiments (not comparable)
    if config.data.target_landmarks is not None:
        print(f"  Skipping {exp_name}: per-landmark binary (not comparable)")
        return None

    # Skip SSL feature experiments if model needs transformers
    # They'll still work if transformers is installed
    feature_type = config.model.feature_type

    # Load model
    model, ckpt_metrics = load_experiment_model(exp_dir, config, device)
    if model is None:
        print(f"  Skipping {exp_name}: could not load model")
        return None

    # Load split
    if not split_path.exists():
        print(f"  Skipping {exp_name}: no data_split.json")
        return None
    train_stems, test_stems = load_split(str(split_path))

    # Create dataset
    mel_config = {
        'sample_rate': config.mel.sample_rate,
        'n_mels': config.mel.n_mels,
        'n_fft': config.mel.n_fft,
        'hop_length': config.mel.hop_length,
        'f_min': config.mel.f_min,
        'f_max': config.mel.f_max,
        'normalize': config.mel.normalize,
    }

    test_dataset = LandmarkDataset(
        wav_dir=project_root / config.data.wav_dir,
        textgrid_dir=project_root / config.data.textgrid_dir,
        file_list=test_stems,
        max_duration_sec=config.data.max_duration_sec,
        use_soft_labels=config.data.use_soft_labels,
        mel_config=mel_config,
        return_metadata=True,
        feature_type=feature_type,
    )

    # Run inference
    results = run_inference(model, test_dataset, config, device)

    # Compute metrics at multiple tolerances
    eval_results = {
        'experiment': exp_name,
        'model_type': config.model.model_type,
        'feature_type': feature_type,
        'loss_type': config.training.loss_type,
        'test_samples': len(test_stems),
        'total_predictions': sum(len(r['pred_landmarks']) for r in results),
        'total_ground_truth': sum(len(r['true_landmarks']) for r in results),
    }

    # Get best val F1 from history
    history_path = exp_dir / 'history.json'
    if history_path.exists():
        with open(history_path) as f:
            history = json.load(f)
        eval_results['best_val_f1'] = max(history['val_f1'])
        eval_results['num_epochs'] = len(history['val_f1'])

    for tol in [10, 20, 30, 40, 50]:
        metrics = compute_metrics_at_tolerance(results, tol)
        eval_results[f'metrics_{tol}ms'] = metrics

    # Save
    output_path = exp_dir / 'landmark_eval.json'
    with open(output_path, 'w') as f:
        json.dump(eval_results, f, indent=2, default=float)
    print(f"  Saved: {output_path}")

    # Summary
    m20 = eval_results['metrics_20ms']
    print(f"  Macro F1@20ms: {m20['macro_avg']['f1']:.4f}")
    print(f"  Micro F1@20ms: {m20['micro_avg']['f1']:.4f}")

    return eval_results


def main():
    parser = argparse.ArgumentParser(description='Evaluate all experiments')
    parser.add_argument('--experiments', nargs='+', default=None,
                        help='Specific experiments to evaluate')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=str, default=None,
                        help='Path for combined results JSON')
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    experiments = args.experiments or ALL_EXPERIMENTS

    print(f"Device: {args.device}")
    print(f"Experiments to evaluate: {len(experiments)}")
    print("=" * 60)

    all_results = {}
    for exp_name in experiments:
        print(f"\n{'='*60}")
        print(f"Evaluating: {exp_name}")
        print(f"{'='*60}")

        try:
            result = evaluate_experiment(exp_name, project_root, args.device)
            if result is not None:
                all_results[exp_name] = result
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Save combined results
    output_path = args.output or str(project_root / 'outputs' / 'all_experiments_eval.json')
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nCombined results saved to: {output_path}")

    # Print summary table
    print(f"\n{'='*80}")
    print(f"{'Experiment':<30} {'Features':<10} {'Loss':<12} {'Val F1':<8} {'F1@20ms':<8} {'F1@30ms':<8}")
    print(f"{'='*80}")
    for exp_name, r in sorted(all_results.items()):
        val_f1 = r.get('best_val_f1', 0)
        f1_20 = r['metrics_20ms']['macro_avg']['f1']
        f1_30 = r['metrics_30ms']['macro_avg']['f1']
        print(f"{exp_name:<30} {r['feature_type']:<10} {r['loss_type']:<12} {val_f1:<8.4f} {f1_20:<8.4f} {f1_30:<8.4f}")


if __name__ == '__main__':
    main()
