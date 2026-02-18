"""
Compare our landmark detector vs. AutoLandmark on TIMIT test set.

Computes two metrics:
  1. LER (Landmark Error Rate) - edit distance on ordered label sequences (their metric)
  2. Time-based P/R/F1 - tolerance-window matching (our metric)

For clean correspondences only (Tier 1: f/b/s = Fc/Fr, Sc/Sr, Nc/Nr)
and supplementary (Tier 2: adds v/g mapping with placement caveats).

Usage:
    python scripts/compare_autolandmark.py --max-files 10 --device cuda
    python scripts/compare_autolandmark.py --experiments E1_single_multiclass E5_hubert --device cuda
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json
import re
import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict
from tqdm import tqdm

from src.utils.config import load_config
from src.models.classifier import create_model
from src.data.preprocessing import MelSpectrogramExtractor
from src.evaluation.post_processing import extract_landmarks_from_probs
from src.data.textgrid_parser import LANDMARK_TO_IDX, IDX_TO_LANDMARK

# ── Landmark correspondence ──────────────────────────────────────────────────

# AutoLandmark label -> our landmark class(es)
# Tier 1 (clean): direct onset/offset correspondence
TIER1_GT_TO_OURS = {
    'f+': 'Fc', 'f-': 'Fr',
    'b+': 'Sc', 'b-': 'Sr',
    's+': 'Nc', 's-': 'Nr',
}

# Tier 2 (supplementary): v/g map to V with placement caveats
TIER2_GT_TO_OURS = {
    **TIER1_GT_TO_OURS,
    'v+': 'V', 'v-': 'V',
    'g+': 'V', 'g-': 'V',
}

# Our class -> AutoLandmark letter (for LER: strip +/-)
OURS_TO_AUTOLM_LETTER = {
    'Fc': 'f', 'Fr': 'f',
    'Sc': 'b', 'Sr': 'b',
    'Nc': 's', 'Nr': 's',
    'V': 'v',   # supplementary
}

TIER1_LETTERS = {'f', 'b', 's'}
TIER2_LETTERS = {'f', 'b', 's', 'v', 'g'}


# ── GT parsing ───────────────────────────────────────────────────────────────

def parse_autolandmark_gt(gt_path):
    """
    Parse AutoLandmark ground truth file.

    Format per line:
        /path/to/TIMIT/TEST/DR2/MTMR0/SI673.PHN: 2275:f+ 4135:f- ...

    Returns:
        dict[file_key] -> list[(time_sec, label)]
        file_key is e.g. "TEST/DR2/MTMR0/SI673"
    """
    gt = {}
    with open(gt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Split on first colon+space to separate path from landmarks
            # But the path itself contains colons (drive letter on Windows won't
            # appear since the original paths are Unix).  The format is:
            #   <path>.PHN: <sample>:<label> <sample>:<label> ...
            # Strategy: find ".PHN: " as separator
            phn_idx = line.find('.PHN:')
            if phn_idx == -1:
                continue
            file_part = line[:phn_idx + 4]   # includes .PHN
            data_part = line[phn_idx + 5:].strip()

            # Extract file key: everything from "TIMIT" onward, strip extension
            timit_idx = file_part.find('TIMIT')
            if timit_idx == -1:
                continue
            rel_path = file_part[timit_idx:]          # TIMIT/TEST/DR2/.../SI673.PHN
            file_key = rel_path.replace('\\', '/')
            # Remove "TIMIT/" prefix and ".PHN" extension
            file_key = file_key[len('TIMIT/'):]       # TEST/DR2/.../SI673.PHN
            file_key = file_key[:-4]                   # TEST/DR2/.../SI673

            # Parse landmarks
            landmarks = []
            for token in data_part.split():
                if ':' not in token:
                    continue
                time_str, label = token.split(':', 1)
                try:
                    sample = float(time_str)  # handles scientific notation
                except ValueError:
                    continue
                time_sec = sample / 16000.0
                landmarks.append((time_sec, label))

            landmarks.sort(key=lambda x: x[0])
            gt[file_key] = landmarks

    return gt


# ── TIMIT WAV discovery ──────────────────────────────────────────────────────

def discover_timit_wavs(timit_root, file_keys):
    """
    Map GT file keys to actual WAV file paths.

    Returns dict[file_key] -> Path, and list of missing keys.
    """
    timit_root = Path(timit_root)
    found = {}
    missing = []

    for key in file_keys:
        # key = "TEST/DR2/MTMR0/SI673"
        # Try .WAV.wav first (converted), then .WAV (original NIST)
        for ext in ['.WAV.wav', '.WAV', '.wav']:
            candidate = timit_root / (key + ext)
            if candidate.exists():
                found[key] = candidate
                break
        else:
            missing.append(key)

    return found, missing


# ── Model loading ────────────────────────────────────────────────────────────

def load_experiment(exp_name, project_root, device='cuda'):
    """Load experiment config and model."""
    exp_dir = project_root / 'outputs' / exp_name
    config_path = exp_dir / 'config.yaml'
    checkpoint_path = exp_dir / 'best_model.pt'

    if not config_path.exists():
        raise FileNotFoundError(f"No config.yaml in {exp_dir}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"No best_model.pt in {exp_dir}")

    config = load_config(str(config_path))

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

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model, config


def create_feature_extractor_for_config(config, device='cuda'):
    """Create the appropriate feature extractor for a config."""
    feature_type = config.model.feature_type

    if feature_type == 'mel':
        extractor = MelSpectrogramExtractor(
            sample_rate=config.mel.sample_rate,
            n_mels=config.mel.n_mels,
            n_fft=config.mel.n_fft,
            hop_length=config.mel.hop_length,
            f_min=config.mel.f_min,
            f_max=config.mel.f_max,
            normalize=config.mel.normalize,
        )
        frame_shift_ms = config.mel.hop_length / config.mel.sample_rate * 1000
        return extractor, frame_shift_ms, 'mel'

    elif feature_type in ('hubert', 'wav2vec2'):
        if feature_type == 'hubert':
            from src.models.feature_extractors import HuBERTFeatureExtractor
            extractor = HuBERTFeatureExtractor(freeze=True)
        else:
            from src.models.feature_extractors import Wav2Vec2FeatureExtractor
            extractor = Wav2Vec2FeatureExtractor(freeze=True)
        extractor = extractor.to(device)
        extractor.eval()
        return extractor, 20.0, feature_type

    elif feature_type == 'hybrid':
        from src.models.feature_extractors import HybridFeatureExtractor
        extractor = HybridFeatureExtractor(
            pretrained_model='wav2vec2',
            freeze_pretrained=True,
        )
        extractor = extractor.to(device)
        extractor.eval()
        frame_shift_ms = config.mel.hop_length / config.mel.sample_rate * 1000
        return extractor, frame_shift_ms, 'hybrid'

    else:
        raise ValueError(f"Unknown feature type: {feature_type}")


# ── Inference ────────────────────────────────────────────────────────────────

def run_inference_on_timit(model, feature_extractor, feat_type, frame_shift_ms,
                           wav_paths, device='cuda', max_files=None):
    """
    Run inference on TIMIT WAV files.

    Returns dict[file_key] -> list[(time_sec, class_idx, confidence)]
    """
    predictions = {}
    mel_extractor = MelSpectrogramExtractor()  # for loading audio in SSL cases

    keys = list(wav_paths.keys())
    if max_files is not None:
        keys = keys[:max_files]

    for key in tqdm(keys, desc="  Inference"):
        wav_path = wav_paths[key]

        try:
            if feat_type == 'mel':
                # MelSpectrogramExtractor
                features = feature_extractor.extract_from_file(wav_path)
                features_batch = features.unsqueeze(0).to(device)
            else:
                # SSL or hybrid: need raw waveform
                waveform, sr = mel_extractor.load_audio(wav_path)
                waveform = waveform.to(device)  # (1, samples)
                with torch.no_grad():
                    features = feature_extractor(waveform)  # (1, T, D)
                features_batch = features

            with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                output = model(features_batch)
                probs = F.softmax(output, dim=-1)

            probs = probs.squeeze(0).cpu()

            # Extract predicted landmarks
            pred_landmarks = extract_landmarks_from_probs(
                probs.unsqueeze(0),
                frame_shift_ms=frame_shift_ms,
                threshold=0.5,
                min_distance_frames=3,
                prominence=0.2,
            )[0]

            predictions[key] = pred_landmarks

        except Exception as e:
            print(f"  Error on {key}: {e}")
            predictions[key] = []

    return predictions


# ── LER computation ──────────────────────────────────────────────────────────

def levenshtein_distance(ref, hyp):
    """Compute Levenshtein edit distance between two sequences."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)

    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                d[i][j] = d[i - 1][j - 1]
            else:
                d[i][j] = min(d[i - 1][j] + 1,
                              d[i][j - 1] + 1,
                              d[i - 1][j - 1] + 1)

    return d[n][m]


def compute_ler(gt_data, predictions, selected_letters):
    """
    Compute Landmark Error Rate (LER) using edit distance.

    Args:
        gt_data: dict[file_key] -> list[(time_sec, label)]
        predictions: dict[file_key] -> list[(time_sec, class_idx, confidence)]
        selected_letters: set of letters to include (e.g. {'f','b','s'})

    Returns:
        dict with per-file and average LER
    """
    file_lers = {}
    total_ler = 0.0
    count = 0

    for key in gt_data:
        if key not in predictions:
            continue

        # Build GT label sequence: filter to selected letters, strip +/-
        gt_seq = []
        for time_sec, label in gt_data[key]:
            letter = label.rstrip('+-')
            if letter in selected_letters:
                gt_seq.append(letter)

        if len(gt_seq) == 0:
            continue

        # Build prediction sequence: map our class names to letters
        pred_lms = predictions[key]
        pred_seq = []
        for time_sec, cls_idx, conf in pred_lms:
            cls_name = IDX_TO_LANDMARK.get(cls_idx, 'unknown')
            letter = OURS_TO_AUTOLM_LETTER.get(cls_name)
            if letter and letter in selected_letters:
                pred_seq.append(letter)

        if len(pred_seq) == 0:
            # All insertions needed = len(gt_seq)
            ler = 1.0
        else:
            edit_dist = levenshtein_distance(gt_seq, pred_seq)
            ler = edit_dist / len(gt_seq)

        file_lers[key] = ler
        total_ler += ler
        count += 1

    avg_ler = total_ler / count if count > 0 else float('nan')
    return {
        'average_ler': avg_ler,
        'num_files': count,
        'per_file': file_lers,
    }


# ── Time-based P/R/F1 ───────────────────────────────────────────────────────

def compute_timed_metrics(gt_data, predictions, gt_to_ours_map, tolerance_ms):
    """
    Compute time-based P/R/F1 for clean correspondences.

    Args:
        gt_data: dict[file_key] -> list[(time_sec, label)]
        predictions: dict[file_key] -> list[(time_sec, class_idx, confidence)]
        gt_to_ours_map: dict mapping GT labels to our landmark names
        tolerance_ms: tolerance in ms

    Returns:
        dict with per-class and aggregate metrics
    """
    tol_sec = tolerance_ms / 1000.0
    stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})

    # Determine which of our classes are involved
    our_classes_in_map = set(gt_to_ours_map.values())

    for key in gt_data:
        if key not in predictions:
            continue

        # Build GT list in our class space
        gt_mapped = []
        for time_sec, label in gt_data[key]:
            if label in gt_to_ours_map:
                our_name = gt_to_ours_map[label]
                our_idx = LANDMARK_TO_IDX[our_name]
                gt_mapped.append((time_sec, our_idx))

        # Filter predictions to only relevant classes
        pred_lms = []
        for time_sec, cls_idx, conf in predictions[key]:
            cls_name = IDX_TO_LANDMARK.get(cls_idx, 'unknown')
            if cls_name in our_classes_in_map:
                pred_lms.append((time_sec, cls_idx, conf))

        # Match predictions to GT
        matched_gt = set()
        for pred_time, pred_cls, conf in pred_lms:
            cls_name = IDX_TO_LANDMARK.get(pred_cls, 'unknown')
            best_match = None
            best_dist = float('inf')

            for i, (gt_time, gt_cls) in enumerate(gt_mapped):
                if gt_cls != pred_cls or i in matched_gt:
                    continue
                dist = abs(pred_time - gt_time)
                if dist <= tol_sec and dist < best_dist:
                    best_match = i
                    best_dist = dist

            if best_match is not None:
                stats[cls_name]['tp'] += 1
                matched_gt.add(best_match)
            else:
                stats[cls_name]['fp'] += 1

        # Count FN
        for i, (gt_time, gt_cls) in enumerate(gt_mapped):
            cls_name = IDX_TO_LANDMARK.get(gt_cls, 'unknown')
            if i not in matched_gt:
                stats[cls_name]['fn'] += 1

    # Compute per-class metrics
    metrics = {}
    f1_scores = []
    for cls_name in sorted(our_classes_in_map):
        tp = stats[cls_name]['tp']
        fp = stats[cls_name]['fp']
        fn = stats[cls_name]['fn']

        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0

        metrics[cls_name] = {
            'precision': round(p, 4), 'recall': round(r, 4), 'f1': round(f1, 4),
            'tp': tp, 'fp': fp, 'fn': fn,
        }
        f1_scores.append(f1)

    # Aggregates
    total_tp = sum(stats[c]['tp'] for c in our_classes_in_map)
    total_fp = sum(stats[c]['fp'] for c in our_classes_in_map)
    total_fn = sum(stats[c]['fn'] for c in our_classes_in_map)
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0

    metrics['macro_avg'] = {
        'precision': round(np.mean([metrics[c]['precision'] for c in sorted(our_classes_in_map)]), 4),
        'recall': round(np.mean([metrics[c]['recall'] for c in sorted(our_classes_in_map)]), 4),
        'f1': round(np.mean(f1_scores), 4),
    }
    metrics['micro_avg'] = {
        'precision': round(micro_p, 4),
        'recall': round(micro_r, 4),
        'f1': round(micro_f1, 4),
    }

    return metrics


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Compare our landmark detector vs. AutoLandmark on TIMIT')
    parser.add_argument('--experiments', nargs='+',
                        default=['E1_single_multiclass', 'E5_hubert'],
                        help='Experiments to evaluate')
    parser.add_argument('--gt-path', type=str,
                        default=r'C:\Users\nuevo-gaps\mateo\lexi\datasets\Landmark_Dataset\Data\test_landmark.txt',
                        help='Path to AutoLandmark ground truth')
    parser.add_argument('--timit-root', type=str,
                        default=r'C:\Users\nuevo-gaps\mateo\lexi\datasets\TIMIT',
                        help='Path to TIMIT root directory')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max-files', type=int, default=None,
                        help='Limit number of files for debugging')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: outputs/timit_comparison)')
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    output_dir = Path(args.output_dir) if args.output_dir else project_root / 'outputs' / 'timit_comparison'
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {args.device}")
    print(f"Experiments: {args.experiments}")
    print()

    # ── Step 1: Parse GT ─────────────────────────────────────────────────
    print("=" * 60)
    print("Step 1: Parsing AutoLandmark ground truth")
    print("=" * 60)
    gt_data = parse_autolandmark_gt(args.gt_path)
    print(f"  Parsed {len(gt_data)} files")

    # Stats
    total_lms = sum(len(v) for v in gt_data.values())
    label_counts = defaultdict(int)
    for lms in gt_data.values():
        for _, label in lms:
            label_counts[label] += 1
    print(f"  Total landmarks: {total_lms}")
    print(f"  Label distribution:")
    for label in sorted(label_counts, key=label_counts.get, reverse=True):
        print(f"    {label}: {label_counts[label]}")

    # ── Step 2: Discover TIMIT WAVs ──────────────────────────────────────
    print()
    print("=" * 60)
    print("Step 2: Discovering TIMIT WAV files")
    print("=" * 60)
    wav_paths, missing = discover_timit_wavs(args.timit_root, list(gt_data.keys()))
    print(f"  Found: {len(wav_paths)} / {len(gt_data)}")
    if missing:
        print(f"  Missing: {len(missing)}")
        if len(missing) <= 5:
            for m in missing:
                print(f"    {m}")

    if len(wav_paths) == 0:
        print("ERROR: No TIMIT WAV files found. Check --timit-root path.")
        sys.exit(1)

    # ── Step 3: Run experiments ──────────────────────────────────────────
    all_results = {}

    for exp_name in args.experiments:
        print()
        print("=" * 60)
        print(f"Experiment: {exp_name}")
        print("=" * 60)

        try:
            model, config = load_experiment(exp_name, project_root, args.device)
        except FileNotFoundError as e:
            print(f"  Skipping: {e}")
            continue

        print(f"  Feature type: {config.model.feature_type}")
        print(f"  Model type: {config.model.model_type}")

        # Create feature extractor
        feat_ext, frame_shift_ms, feat_type = create_feature_extractor_for_config(
            config, args.device)
        print(f"  Frame shift: {frame_shift_ms}ms")

        # Run inference
        print(f"  Running inference on {min(len(wav_paths), args.max_files or len(wav_paths))} files...")
        predictions = run_inference_on_timit(
            model, feat_ext, feat_type, frame_shift_ms,
            wav_paths, device=args.device, max_files=args.max_files)

        total_preds = sum(len(v) for v in predictions.values())
        print(f"  Total predictions: {total_preds}")

        # ── Compute LER ─────────────────────────────────────────────────
        print()
        print(f"  --- LER (Landmark Error Rate) ---")

        ler_tier1 = compute_ler(gt_data, predictions, TIER1_LETTERS)
        print(f"  Tier 1 (f,b,s): LER = {ler_tier1['average_ler']:.4f}  ({ler_tier1['num_files']} files)")

        ler_tier2 = compute_ler(gt_data, predictions, TIER2_LETTERS)
        print(f"  Tier 2 (f,b,s,v,g): LER = {ler_tier2['average_ler']:.4f}  ({ler_tier2['num_files']} files)")

        # ── Compute time-based F1 ───────────────────────────────────────
        print()
        print(f"  --- Time-based P/R/F1 (Tier 1: clean correspondences) ---")

        exp_results = {
            'experiment': exp_name,
            'feature_type': config.model.feature_type,
            'total_predictions': total_preds,
            'num_files_evaluated': len(predictions),
            'ler_tier1': ler_tier1['average_ler'],
            'ler_tier2': ler_tier2['average_ler'],
        }

        for tol_ms in [20, 30, 50]:
            metrics_t1 = compute_timed_metrics(
                gt_data, predictions, TIER1_GT_TO_OURS, tol_ms)

            exp_results[f'tier1_metrics_{tol_ms}ms'] = metrics_t1

            if tol_ms == 30:
                print(f"  @{tol_ms}ms tolerance:")
                for cls_name in sorted(set(TIER1_GT_TO_OURS.values())):
                    m = metrics_t1.get(cls_name, {})
                    print(f"    {cls_name}: P={m.get('precision',0):.3f}  R={m.get('recall',0):.3f}  F1={m.get('f1',0):.3f}")
                print(f"    Macro: P={metrics_t1['macro_avg']['precision']:.3f}  "
                      f"R={metrics_t1['macro_avg']['recall']:.3f}  "
                      f"F1={metrics_t1['macro_avg']['f1']:.3f}")
                print(f"    Micro: P={metrics_t1['micro_avg']['precision']:.3f}  "
                      f"R={metrics_t1['micro_avg']['recall']:.3f}  "
                      f"F1={metrics_t1['micro_avg']['f1']:.3f}")

        # Tier 2 at 30ms
        metrics_t2_30 = compute_timed_metrics(
            gt_data, predictions, TIER2_GT_TO_OURS, 30)
        exp_results['tier2_metrics_30ms'] = metrics_t2_30

        print()
        print(f"  --- Time-based P/R/F1 (Tier 2: +v/g, 30ms) ---")
        for cls_name in sorted(set(TIER2_GT_TO_OURS.values())):
            m = metrics_t2_30.get(cls_name, {})
            print(f"    {cls_name}: P={m.get('precision',0):.3f}  R={m.get('recall',0):.3f}  F1={m.get('f1',0):.3f}")
        print(f"    Macro: P={metrics_t2_30['macro_avg']['precision']:.3f}  "
              f"R={metrics_t2_30['macro_avg']['recall']:.3f}  "
              f"F1={metrics_t2_30['macro_avg']['f1']:.3f}")

        # Remove per-file LER data from saved results (too large)
        ler_tier1_save = {k: v for k, v in ler_tier1.items() if k != 'per_file'}
        ler_tier2_save = {k: v for k, v in ler_tier2.items() if k != 'per_file'}
        exp_results['ler_tier1_detail'] = ler_tier1_save
        exp_results['ler_tier2_detail'] = ler_tier2_save

        all_results[exp_name] = exp_results

        # Save per-experiment results
        exp_out = output_dir / f'{exp_name}_timit_eval.json'
        with open(exp_out, 'w') as f:
            json.dump(exp_results, f, indent=2, default=float)
        print(f"\n  Saved: {exp_out}")

        # Free GPU memory
        del model, feat_ext
        if args.device == 'cuda':
            torch.cuda.empty_cache()

    # ── Summary table ────────────────────────────────────────────────────
    print()
    print("=" * 80)
    print("SUMMARY: Our Models vs. AutoLandmark on TIMIT Test Set")
    print("=" * 80)

    # AutoLandmark reference values from paper (Table 1)
    print()
    print("AutoLandmark reported LER (from paper):")
    print("  Basic model:    LER = 0.4233 (f,b,g,s,v)")
    print("  Advanced model: LER = 0.4109 (f,b,g,s,v)")
    print()

    header = f"{'Experiment':<25} {'Features':<10} {'LER-T1':<10} {'LER-T2':<10} {'F1@20ms':<10} {'F1@30ms':<10} {'F1@50ms':<10}"
    print(header)
    print("-" * len(header))

    for exp_name, r in sorted(all_results.items()):
        ler_t1 = r['ler_tier1']
        ler_t2 = r['ler_tier2']
        f1_20 = r.get('tier1_metrics_20ms', {}).get('micro_avg', {}).get('f1', 0)
        f1_30 = r.get('tier1_metrics_30ms', {}).get('micro_avg', {}).get('f1', 0)
        f1_50 = r.get('tier1_metrics_50ms', {}).get('micro_avg', {}).get('f1', 0)
        print(f"{exp_name:<25} {r['feature_type']:<10} {ler_t1:<10.4f} {ler_t2:<10.4f} "
              f"{f1_20:<10.4f} {f1_30:<10.4f} {f1_50:<10.4f}")

    # Save combined results
    combined_out = output_dir / 'timit_comparison_all.json'
    with open(combined_out, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)
    print(f"\nCombined results saved to: {combined_out}")


if __name__ == '__main__':
    main()
