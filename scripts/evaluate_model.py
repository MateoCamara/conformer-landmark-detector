"""
Comprehensive evaluation script with visualizations for presentation.

Generates:
- ROC curves per class
- Precision at different tolerance thresholds
- Distance distribution to ground truth landmarks
- Confusion matrix
- Example spectrograms with predictions vs ground truth
- Per-class performance summary
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix, precision_recall_curve
from collections import defaultdict
from tqdm import tqdm
import json
import librosa
import librosa.display

from src.data.dataset import LandmarkDataset, load_split, load_split3
from src.data.textgrid_parser import LANDMARK_TO_IDX, IDX_TO_LANDMARK, VALID_LANDMARKS
from src.models.classifier import LandmarkClassifier
from src.evaluation.post_processing import extract_landmarks_from_probs
from src.utils.hub import load_landmark_model


# Landmark names for display
LANDMARK_NAMES = ['bg', 'V', 'G', 'Sc', 'Sr', 'Fc', 'Fr', 'Nc', 'Nr']
LANDMARK_COLORS = {
    'V': '#e41a1c',    # Red
    'G': '#ff7f00',    # Orange
    'Sc': '#4daf4a',   # Green
    'Sr': '#377eb8',   # Blue
    'Fc': '#984ea3',   # Purple
    'Fr': '#f781bf',   # Pink
    'Nc': '#a65628',   # Brown
    'Nr': '#999999'    # Gray
}

# Optimized per-class detection thresholds (found via F1 optimization at 20ms tolerance)
# These thresholds maximize F1 score for each landmark class independently
OPTIMAL_THRESHOLDS = {
    1: 0.35,  # V  - Vowels: medium-low threshold, model is somewhat confident
    2: 0.35,  # G  - Glides: medium-low threshold
    3: 0.30,  # Sc - Stop closure: low threshold, model is very confident
    4: 0.30,  # Sr - Stop release: low threshold, model is very confident
    5: 0.75,  # Fc - Fricative closure: high threshold, need to be selective
    6: 0.45,  # Fr - Fricative release: medium threshold
    7: 0.90,  # Nc - Nasal closure: very high threshold, many false positives otherwise
    8: 0.85,  # Nr - Nasal release: high threshold
}


def load_model(checkpoint_path, device='cuda'):
    """
    Load a trained model from a .pt checkpoint (architecture read from the
    embedded config), a hub export directory, or a HuggingFace repo id.
    """
    model, hub_config, thresholds = load_landmark_model(checkpoint_path, device=device)
    metrics = hub_config.get('val_metrics', {})
    return model, metrics, thresholds


def run_inference(model, dataset, device='cuda', per_class_thresholds=None):
    """Run inference on dataset and collect predictions."""
    if per_class_thresholds is None:
        per_class_thresholds = OPTIMAL_THRESHOLDS
    results = []

    for idx in tqdm(range(len(dataset)), desc="Running inference"):
        mel, labels, metadata = dataset[idx]

        mel = mel.unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(mel)
            probs = F.softmax(logits, dim=-1)

        probs = probs.squeeze(0).cpu()

        # Extract predicted landmarks using optimized per-class thresholds
        pred_landmarks = extract_landmarks_from_probs(
            probs.unsqueeze(0),
            frame_shift_ms=10.0,
            threshold=0.5,  # Fallback threshold
            min_distance_frames=3,
            per_class_threshold=per_class_thresholds
        )[0]

        results.append({
            'file_stem': metadata['file_stem'],
            'probs': probs.numpy(),
            'labels': labels.numpy() if isinstance(labels, torch.Tensor) else labels,
            'pred_landmarks': pred_landmarks,
            'true_landmarks': metadata['landmarks'],
            'num_frames': metadata['num_frames'],
            'metadata': metadata
        })

    return results


def find_optimal_thresholds(results, tolerance_ms=20, thresholds=None):
    """
    Find optimal detection thresholds by sweeping and maximizing F1.

    Returns:
        dict with 'global' optimal threshold and 'per_class' optimal thresholds
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 0.95, 0.05)

    tol_sec = tolerance_ms / 1000.0

    # Store F1 scores for each threshold
    global_f1_by_threshold = []
    per_class_f1_by_threshold = {cls: [] for cls in LANDMARK_NAMES[1:]}

    for thresh in thresholds:
        # Re-extract landmarks with this threshold
        all_tp = defaultdict(int)
        all_fp = defaultdict(int)
        all_fn = defaultdict(int)

        for r in results:
            probs = torch.tensor(r['probs']).unsqueeze(0)
            true_lms = r['true_landmarks']

            # Extract landmarks with current threshold
            pred_lms = extract_landmarks_from_probs(
                probs,
                frame_shift_ms=10.0,
                threshold=thresh,
                min_distance_frames=3
            )[0]

            # Match predictions to ground truth
            matched_true = set()

            for pred_time, pred_cls, conf in pred_lms:
                cls_name = IDX_TO_LANDMARK.get(pred_cls, 'unknown')
                if cls_name == 'background':
                    continue

                # Find best matching true landmark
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
                    all_tp[cls_name] += 1
                    matched_true.add(best_match)
                else:
                    all_fp[cls_name] += 1

            # Count false negatives
            for i, (true_time, true_cls) in enumerate(true_lms):
                cls_name = IDX_TO_LANDMARK.get(true_cls, 'unknown')
                if cls_name != 'background' and i not in matched_true:
                    all_fn[cls_name] += 1

        # Compute F1 for each class
        class_f1s = []
        for cls_name in LANDMARK_NAMES[1:]:
            tp = all_tp[cls_name]
            fp = all_fp[cls_name]
            fn = all_fn[cls_name]

            p = tp / (tp + fp) if (tp + fp) > 0 else 0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0

            per_class_f1_by_threshold[cls_name].append(f1)
            class_f1s.append(f1)

        global_f1_by_threshold.append(np.mean(class_f1s))

    # Find optimal thresholds
    best_global_idx = np.argmax(global_f1_by_threshold)
    best_global_threshold = thresholds[best_global_idx]
    best_global_f1 = global_f1_by_threshold[best_global_idx]

    per_class_optimal = {}
    per_class_best_f1s = []
    for cls_name in LANDMARK_NAMES[1:]:
        best_idx = np.argmax(per_class_f1_by_threshold[cls_name])
        best_f1 = per_class_f1_by_threshold[cls_name][best_idx]
        per_class_optimal[cls_name] = {
            'threshold': thresholds[best_idx],
            'f1': best_f1
        }
        per_class_best_f1s.append(best_f1)

    # Compute combined F1 when using per-class optimal thresholds
    combined_per_class_f1 = np.mean(per_class_best_f1s)

    return {
        'global': {
            'threshold': best_global_threshold,
            'f1': best_global_f1
        },
        'per_class': per_class_optimal,
        'combined_per_class_f1': combined_per_class_f1,
        'thresholds': thresholds.tolist(),
        'global_f1_curve': global_f1_by_threshold,
        'per_class_f1_curves': {k: v for k, v in per_class_f1_by_threshold.items()}
    }


def plot_threshold_optimization(threshold_results, output_dir):
    """Plot threshold optimization results."""
    thresholds = threshold_results['thresholds']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Global F1 vs threshold
    ax1 = axes[0]
    ax1.plot(thresholds, threshold_results['global_f1_curve'], 'b-', lw=2, marker='o')
    best_thresh = threshold_results['global']['threshold']
    best_f1 = threshold_results['global']['f1']
    ax1.axvline(best_thresh, color='red', linestyle='--', label=f'Optimal: {best_thresh:.2f}')
    ax1.scatter([best_thresh], [best_f1], color='red', s=100, zorder=5)
    ax1.set_xlabel('Detection Threshold')
    ax1.set_ylabel('Macro F1 Score')
    ax1.set_title(f'Global Threshold Optimization\nOptimal: {best_thresh:.2f} (F1={best_f1:.3f})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0.1, 0.9])

    # Right: Per-class F1 vs threshold
    ax2 = axes[1]
    for cls_name in LANDMARK_NAMES[1:]:
        color = LANDMARK_COLORS.get(cls_name, 'gray')
        f1_curve = threshold_results['per_class_f1_curves'][cls_name]
        best_cls_thresh = threshold_results['per_class'][cls_name]['threshold']
        ax2.plot(thresholds, f1_curve, color=color, lw=1.5, label=f'{cls_name} ({best_cls_thresh:.2f})')

    ax2.set_xlabel('Detection Threshold')
    ax2.set_ylabel('F1 Score')
    ax2.set_title('Per-Class Threshold Optimization')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0.1, 0.9])

    plt.tight_layout()
    plt.savefig(output_dir / 'threshold_optimization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: threshold_optimization.png")

    return threshold_results


def compute_distances(results):
    """Compute distances between predicted and true landmarks."""
    distances = defaultdict(list)

    for r in results:
        pred_lms = r['pred_landmarks']
        true_lms = r['true_landmarks']

        # For each predicted landmark, find closest true landmark of same class
        for pred_time, pred_cls, conf in pred_lms:
            cls_name = IDX_TO_LANDMARK.get(pred_cls, 'unknown')

            # Find matching true landmarks
            matching_true = [(t, c) for t, c in true_lms if c == pred_cls]

            if matching_true:
                min_dist = min(abs(pred_time - t) for t, c in matching_true)
                distances[cls_name].append(min_dist * 1000)  # Convert to ms

    return distances


def compute_precision_at_tolerance(results, tolerances_ms=[10, 15, 20, 25, 30, 40, 50]):
    """Compute precision at different tolerance thresholds."""
    precision_by_tol = {tol: defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
                        for tol in tolerances_ms}

    for r in results:
        pred_lms = r['pred_landmarks']
        true_lms = r['true_landmarks']

        for tol in tolerances_ms:
            tol_sec = tol / 1000.0
            matched_true = set()

            for pred_time, pred_cls, conf in pred_lms:
                cls_name = IDX_TO_LANDMARK.get(pred_cls, 'unknown')
                if cls_name == 'background':
                    continue

                # Find best matching true landmark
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
                    precision_by_tol[tol][cls_name]['tp'] += 1
                    matched_true.add(best_match)
                else:
                    precision_by_tol[tol][cls_name]['fp'] += 1

            # Count false negatives
            for i, (true_time, true_cls) in enumerate(true_lms):
                cls_name = IDX_TO_LANDMARK.get(true_cls, 'unknown')
                if cls_name == 'background':
                    continue
                if i not in matched_true:
                    precision_by_tol[tol][cls_name]['fn'] += 1

    return precision_by_tol


def plot_roc_curves(results, output_dir):
    """Plot ROC curves for each landmark class."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    all_probs = np.concatenate([r['probs'] for r in results], axis=0)
    all_labels = np.concatenate([r['labels'] for r in results], axis=0)

    # Convert soft labels to hard if needed
    if all_labels.ndim == 2:
        all_labels_hard = all_labels.argmax(axis=1)
    else:
        all_labels_hard = all_labels

    for idx, cls_name in enumerate(LANDMARK_NAMES[1:]):  # Skip background
        cls_idx = idx + 1
        ax = axes[idx]

        # Binary labels for this class
        y_true = (all_labels_hard == cls_idx).astype(int)
        y_score = all_probs[:, cls_idx]

        if y_true.sum() > 0:
            fpr, tpr, _ = roc_curve(y_true, y_score)
            roc_auc = auc(fpr, tpr)

            color = LANDMARK_COLORS.get(cls_name, 'blue')
            ax.plot(fpr, tpr, color=color, lw=2, label=f'AUC = {roc_auc:.3f}')
            ax.plot([0, 1], [0, 1], 'k--', lw=1)
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'{cls_name} - ROC Curve')
            ax.legend(loc='lower right')
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1.05])
        else:
            ax.text(0.5, 0.5, 'No samples', ha='center', va='center')
            ax.set_title(f'{cls_name} - ROC Curve')

    plt.tight_layout()
    plt.savefig(output_dir / 'roc_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: roc_curves.png")


def plot_distance_distribution(distances, output_dir):
    """Plot distribution of distances to true landmarks."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for idx, cls_name in enumerate(LANDMARK_NAMES[1:]):
        ax = axes[idx]

        if cls_name in distances and len(distances[cls_name]) > 0:
            data = distances[cls_name]
            color = LANDMARK_COLORS.get(cls_name, 'blue')

            ax.hist(data, bins=30, color=color, alpha=0.7, edgecolor='black')

            mean_dist = np.mean(data)
            median_dist = np.median(data)

            ax.axvline(mean_dist, color='red', linestyle='--', label=f'Mean: {mean_dist:.1f}ms')
            ax.axvline(median_dist, color='green', linestyle='--', label=f'Median: {median_dist:.1f}ms')
            ax.axvline(20, color='black', linestyle=':', label='20ms threshold')

            ax.set_xlabel('Distance to True Landmark (ms)')
            ax.set_ylabel('Count')
            ax.set_title(f'{cls_name} - Distance Distribution')
            ax.legend(fontsize=8)
            ax.set_xlim([0, 100])
        else:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
            ax.set_title(f'{cls_name}')

    plt.tight_layout()
    plt.savefig(output_dir / 'distance_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: distance_distribution.png")


def plot_precision_at_tolerance(precision_by_tol, output_dir):
    """Plot precision/recall/F1 at different tolerance thresholds."""
    tolerances = sorted(precision_by_tol.keys())

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Compute metrics for each class
    for cls_name in LANDMARK_NAMES[1:]:
        precisions = []
        recalls = []
        f1s = []

        for tol in tolerances:
            stats = precision_by_tol[tol][cls_name]
            tp, fp, fn = stats['tp'], stats['fp'], stats['fn']

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

        color = LANDMARK_COLORS.get(cls_name, 'blue')
        axes[0].plot(tolerances, precisions, marker='o', color=color, label=cls_name)
        axes[1].plot(tolerances, recalls, marker='o', color=color, label=cls_name)
        axes[2].plot(tolerances, f1s, marker='o', color=color, label=cls_name)

    # Also plot overall
    overall_precisions = []
    overall_recalls = []
    overall_f1s = []

    for tol in tolerances:
        total_tp = sum(precision_by_tol[tol][c]['tp'] for c in LANDMARK_NAMES[1:])
        total_fp = sum(precision_by_tol[tol][c]['fp'] for c in LANDMARK_NAMES[1:])
        total_fn = sum(precision_by_tol[tol][c]['fn'] for c in LANDMARK_NAMES[1:])

        p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0

        overall_precisions.append(p)
        overall_recalls.append(r)
        overall_f1s.append(f)

    axes[0].plot(tolerances, overall_precisions, marker='s', color='black', linewidth=2, label='Overall')
    axes[1].plot(tolerances, overall_recalls, marker='s', color='black', linewidth=2, label='Overall')
    axes[2].plot(tolerances, overall_f1s, marker='s', color='black', linewidth=2, label='Overall')

    axes[0].set_xlabel('Tolerance (ms)')
    axes[0].set_ylabel('Precision')
    axes[0].set_title('Precision at Different Tolerances')
    axes[0].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1])

    axes[1].set_xlabel('Tolerance (ms)')
    axes[1].set_ylabel('Recall')
    axes[1].set_title('Recall at Different Tolerances')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1])

    axes[2].set_xlabel('Tolerance (ms)')
    axes[2].set_ylabel('F1 Score')
    axes[2].set_title('F1 Score at Different Tolerances')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(output_dir / 'precision_at_tolerance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: precision_at_tolerance.png")


def plot_confusion_matrix(results, output_dir):
    """Plot confusion matrix for frame-level predictions."""
    all_probs = np.concatenate([r['probs'] for r in results], axis=0)
    all_labels = np.concatenate([r['labels'] for r in results], axis=0)

    # Get predictions and true labels
    preds = all_probs.argmax(axis=1)
    if all_labels.ndim == 2:
        true = all_labels.argmax(axis=1)
    else:
        true = all_labels

    # Compute confusion matrix
    cm = confusion_matrix(true, preds, labels=range(9))

    # Normalize by row (true labels)
    cm_normalized = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=LANDMARK_NAMES, yticklabels=LANDMARK_NAMES,
                ax=axes[0])
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')
    axes[0].set_title('Confusion Matrix (Counts)')

    # Normalized
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=LANDMARK_NAMES, yticklabels=LANDMARK_NAMES,
                ax=axes[1])
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('True')
    axes[1].set_title('Confusion Matrix (Normalized)')

    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: confusion_matrix.png")


def plot_example_prediction(result, wav_dir, output_dir, name_suffix=''):
    """Plot example spectrogram with predictions vs ground truth."""
    file_stem = result['file_stem']
    wav_path = wav_dir / f"{file_stem}.wav"

    if not wav_path.exists():
        print(f"Warning: {wav_path} not found")
        return

    # Load audio
    y, sr = librosa.load(str(wav_path), sr=16000)

    # Compute spectrogram
    D = librosa.amplitude_to_db(
        np.abs(librosa.stft(y, n_fft=400, hop_length=160)),
        ref=np.max
    )

    # Get predictions and ground truth
    probs = result['probs']
    pred_lms = result['pred_landmarks']
    true_lms = result['true_landmarks']

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    # 1. Waveform with landmarks
    times = np.arange(len(y)) / sr
    axes[0].plot(times, y, color='steelblue', linewidth=0.5)
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title(f'Waveform: {file_stem}')

    # Add true landmarks (solid lines)
    for t, cls in true_lms:
        cls_name = IDX_TO_LANDMARK.get(cls, 'unknown')
        color = LANDMARK_COLORS.get(cls_name, 'gray')
        axes[0].axvline(t, color=color, linestyle='-', linewidth=2, alpha=0.8)

    # Add predicted landmarks (dashed lines)
    for t, cls, conf in pred_lms:
        cls_name = IDX_TO_LANDMARK.get(cls, 'unknown')
        color = LANDMARK_COLORS.get(cls_name, 'gray')
        axes[0].axvline(t, color=color, linestyle='--', linewidth=2, alpha=0.6)

    axes[0].set_xlim([0, len(y)/sr])

    # 2. Spectrogram with landmarks
    img = librosa.display.specshow(D, sr=sr, hop_length=160, x_axis='time', y_axis='hz', ax=axes[1])
    axes[1].set_title('Spectrogram with Landmarks (solid=true, dashed=predicted)')

    for t, cls in true_lms:
        cls_name = IDX_TO_LANDMARK.get(cls, 'unknown')
        color = 'white'
        axes[1].axvline(t, color=color, linestyle='-', linewidth=2, alpha=0.9)
        axes[1].text(t, axes[1].get_ylim()[1]*0.95, cls_name, fontsize=9,
                    color='white', ha='center', va='top',
                    bbox=dict(boxstyle='round', facecolor=LANDMARK_COLORS.get(cls_name, 'gray'), alpha=0.8))

    for t, cls, conf in pred_lms:
        cls_name = IDX_TO_LANDMARK.get(cls, 'unknown')
        axes[1].axvline(t, color='yellow', linestyle='--', linewidth=1.5, alpha=0.7)

    # Colorbar removed for cleaner alignment

    # 3. Probability curves
    num_frames = min(probs.shape[0], result['num_frames'])
    frame_times = np.arange(num_frames) * 0.01  # 10ms frame shift

    for cls_idx, cls_name in enumerate(LANDMARK_NAMES[1:], 1):
        color = LANDMARK_COLORS.get(cls_name, 'gray')
        axes[2].plot(frame_times, probs[:num_frames, cls_idx],
                    color=color, label=cls_name, alpha=0.8)

    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('Probability')
    axes[2].set_title('Class Probabilities Over Time')
    axes[2].legend(loc='upper right', ncol=4, fontsize=8)
    axes[2].set_xlim([0, frame_times[-1]])
    axes[2].set_ylim([0, 1])
    axes[2].grid(True, alpha=0.3)

    # Add threshold line
    axes[2].axhline(0.3, color='black', linestyle=':', linewidth=1, label='Threshold')

    plt.tight_layout()
    plt.savefig(output_dir / f'example_{name_suffix}_{file_stem}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: example_{name_suffix}_{file_stem}.png")


def plot_per_class_summary(precision_by_tol, output_dir):
    """Plot per-class performance summary at 20ms tolerance."""
    tol = 20  # Standard tolerance

    classes = LANDMARK_NAMES[1:]
    precisions = []
    recalls = []
    f1s = []

    for cls_name in classes:
        stats = precision_by_tol[tol][cls_name]
        tp, fp, fn = stats['tp'], stats['fp'], stats['fn']

        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0

        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    bars1 = ax.bar(x - width, precisions, width, label='Precision', color='#2ecc71')
    bars2 = ax.bar(x, recalls, width, label='Recall', color='#3498db')
    bars3 = ax.bar(x + width, f1s, width, label='F1', color='#e74c3c')

    ax.set_xlabel('Landmark Type')
    ax.set_ylabel('Score')
    ax.set_title(f'Per-Class Performance at {tol}ms Tolerance')
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.legend()
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(output_dir / 'per_class_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: per_class_summary.png")


def generate_summary_table(precision_by_tol, distances, output_dir):
    """Generate summary table as image."""
    tol = 20

    data = []
    for cls_name in LANDMARK_NAMES[1:]:
        stats = precision_by_tol[tol][cls_name]
        tp, fp, fn = stats['tp'], stats['fp'], stats['fn']

        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0

        mean_dist = np.mean(distances[cls_name]) if cls_name in distances and distances[cls_name] else 0

        data.append([cls_name, f'{p:.3f}', f'{r:.3f}', f'{f:.3f}', f'{mean_dist:.1f}ms', tp, fp, fn])

    # Overall
    total_tp = sum(precision_by_tol[tol][c]['tp'] for c in LANDMARK_NAMES[1:])
    total_fp = sum(precision_by_tol[tol][c]['fp'] for c in LANDMARK_NAMES[1:])
    total_fn = sum(precision_by_tol[tol][c]['fn'] for c in LANDMARK_NAMES[1:])

    overall_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    overall_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    overall_f = 2 * overall_p * overall_r / (overall_p + overall_r) if (overall_p + overall_r) > 0 else 0

    all_dists = [d for dists in distances.values() for d in dists]
    overall_dist = np.mean(all_dists) if all_dists else 0

    data.append(['Overall', f'{overall_p:.3f}', f'{overall_r:.3f}', f'{overall_f:.3f}',
                f'{overall_dist:.1f}ms', total_tp, total_fp, total_fn])

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('tight')
    ax.axis('off')

    columns = ['Class', 'Precision', 'Recall', 'F1', 'Mean Dist', 'TP', 'FP', 'FN']

    table = ax.table(cellText=data, colLabels=columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    # Style header
    for i in range(len(columns)):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    # Style overall row
    for i in range(len(columns)):
        table[(len(data), i)].set_facecolor('#E2EFDA')
        table[(len(data), i)].set_text_props(fontweight='bold')

    plt.title('Landmark Detection Performance Summary (20ms Tolerance)', fontsize=14, fontweight='bold', pad=20)
    plt.savefig(output_dir / 'summary_table.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: summary_table.png")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate a landmark detector')
    parser.add_argument('--checkpoint', type=str,
                        default='outputs/base_real/best_model.pt',
                        help='.pt checkpoint, hub export dir, or HF repo id')
    parser.add_argument('--split', choices=['val', 'test'], default='test',
                        help='Which split to evaluate on')
    parser.add_argument('--split-file', type=str, default='configs/real_split_seed42.json',
                        help='Canonical train/val/test split file')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Default: outputs/evaluation/<checkpoint-parent>_<split>')
    parser.add_argument('--optimize-thresholds', action='store_true',
                        help='Sweep per-class thresholds on this split (use with '
                             '--split val) and write thresholds.json next to the checkpoint')
    parser.add_argument('--thresholds', type=str, default=None,
                        help='thresholds.json to apply (default: alongside checkpoint, '
                             'else the built-in legacy values)')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    # Paths
    project_root = Path(__file__).parent.parent
    checkpoint_path = args.checkpoint if not Path(args.checkpoint).exists() \
        else Path(args.checkpoint)
    split_path = project_root / args.split_file
    wav_dir = project_root / 'dataset' / 'wav'
    textgrid_dir = project_root / 'dataset' / 'textGrid'

    ckpt_tag = Path(str(checkpoint_path)).parent.name if str(checkpoint_path).endswith('.pt') \
        else str(checkpoint_path).replace('/', '_').replace('\\', '_')
    output_dir = Path(args.output_dir) if args.output_dir else \
        project_root / 'outputs' / 'evaluation' / f'{ckpt_tag}_{args.split}'
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    print(f"Using device: {device}")

    # Load model
    print("\nLoading model...")
    model, checkpoint_metrics, hub_thresholds = load_model(checkpoint_path, device)
    print(f"Checkpoint metrics: {checkpoint_metrics}")

    # Resolve per-class thresholds to APPLY (not relevant when optimizing)
    per_class_thresholds = None
    if args.thresholds:
        with open(args.thresholds, encoding='utf-8') as f:
            per_class_thresholds = {int(k): float(v) for k, v in json.load(f).items()}
        print(f"Using thresholds from {args.thresholds}")
    elif hub_thresholds:
        per_class_thresholds = hub_thresholds
        print("Using thresholds bundled with the checkpoint")
    elif str(checkpoint_path).endswith('.pt'):
        sidecar = Path(str(checkpoint_path)).parent / 'thresholds.json'
        if sidecar.exists():
            with open(sidecar, encoding='utf-8') as f:
                per_class_thresholds = {int(k): float(v) for k, v in json.load(f).items()}
            print(f"Using thresholds from {sidecar}")
    if per_class_thresholds is None:
        per_class_thresholds = OPTIMAL_THRESHOLDS
        print("Using built-in legacy thresholds (no thresholds.json found)")

    # Load data split (val and test are disjoint; thresholds must be tuned on val)
    train_stems, val_stems, test_stems = load_split3(split_path)
    eval_stems = val_stems if args.split == 'val' else test_stems
    print(f"\nTrain samples: {len(train_stems)}")
    print(f"Eval split: {args.split} ({len(eval_stems)} samples)")

    # Create datasets
    mel_config = {
        'sample_rate': 16000,
        'n_mels': 80,
        'n_fft': 400,
        'hop_length': 160
    }

    test_dataset = LandmarkDataset(
        wav_dir=wav_dir,
        textgrid_dir=textgrid_dir,
        file_list=eval_stems,
        mel_config=mel_config,
        return_metadata=True
    )

    # Sample train stems to include both VCV syllables and real words
    train_vcv_stems = [s for s in train_stems if not s.startswith('ww_')][:25]
    train_word_stems = [s for s in train_stems if s.startswith('ww_')][:25]
    train_sample_stems = train_vcv_stems + train_word_stems

    train_dataset = LandmarkDataset(
        wav_dir=wav_dir,
        textgrid_dir=textgrid_dir,
        file_list=train_sample_stems,
        mel_config=mel_config,
        return_metadata=True
    )

    # Run inference on the evaluation split
    print(f"\nRunning inference on {args.split} set...")
    test_results = run_inference(model, test_dataset, device, per_class_thresholds)

    # Optionally optimize per-class thresholds ON THIS SPLIT (should be val!)
    threshold_results = None
    if args.optimize_thresholds:
        if args.split != 'val':
            print("\nWARNING: optimizing thresholds on the TEST split leaks test "
                  "information into the operating point. Use --split val.")
        print("\nOptimizing detection thresholds...")
        threshold_results = find_optimal_thresholds(test_results, tolerance_ms=20)
        print(f"  Global optimal threshold: {threshold_results['global']['threshold']:.2f} (F1={threshold_results['global']['f1']:.3f})")
        print(f"  Combined per-class F1: {threshold_results['combined_per_class_f1']:.3f}")
        print("  Per-class optimal thresholds:")
        for cls_name, vals in threshold_results['per_class'].items():
            print(f"    {cls_name}: {vals['threshold']:.2f} (F1={vals['f1']:.3f})")

        per_class_thresholds = {
            LANDMARK_TO_IDX[cls_name]: float(vals['threshold'])
            for cls_name, vals in threshold_results['per_class'].items()
        }
        if str(checkpoint_path).endswith('.pt'):
            thresholds_path = Path(str(checkpoint_path)).parent / 'thresholds.json'
        else:
            thresholds_path = output_dir / 'thresholds.json'
        with open(thresholds_path, 'w', encoding='utf-8') as f:
            json.dump({str(k): v for k, v in per_class_thresholds.items()}, f, indent=2)
        print(f"  Thresholds saved to: {thresholds_path}")

        # Re-extract predictions with the tuned thresholds for the report below
        print("\nRe-running inference with tuned thresholds...")
        test_results = run_inference(model, test_dataset, device, per_class_thresholds)

    print("\nRunning inference on train samples...")
    train_results = run_inference(model, train_dataset, device, per_class_thresholds)

    # Compute metrics
    print("\nComputing metrics...")
    distances = compute_distances(test_results)
    precision_by_tol = compute_precision_at_tolerance(test_results)

    # Generate plots
    print("\nGenerating plots...")

    plot_roc_curves(test_results, output_dir)
    plot_distance_distribution(distances, output_dir)
    plot_precision_at_tolerance(precision_by_tol, output_dir)
    plot_confusion_matrix(test_results, output_dir)
    plot_per_class_summary(precision_by_tol, output_dir)
    generate_summary_table(precision_by_tol, distances, output_dir)
    if threshold_results is not None:
        plot_threshold_optimization(threshold_results, output_dir)

    # Plot example predictions
    print("\nGenerating example predictions...")

    # Find good examples - separate VCV syllables and real words
    test_vcv = [r for r in test_results if len(r['true_landmarks']) >= 3 and not r['file_stem'].startswith('ww_')]
    test_words = [r for r in test_results if len(r['true_landmarks']) >= 3 and r['file_stem'].startswith('ww_')]
    train_vcv = [r for r in train_results if len(r['true_landmarks']) >= 3 and not r['file_stem'].startswith('ww_')]
    train_words = [r for r in train_results if len(r['true_landmarks']) >= 3 and r['file_stem'].startswith('ww_')]

    # Plot VCV examples
    if test_vcv:
        for i, result in enumerate(test_vcv[:2]):
            plot_example_prediction(result, wav_dir, output_dir, f'test_vcv_{i+1}')

    # Plot real word examples
    if test_words:
        for i, result in enumerate(test_words[:2]):
            plot_example_prediction(result, wav_dir, output_dir, f'test_word_{i+1}')

    if train_vcv:
        for i, result in enumerate(train_vcv[:1]):
            plot_example_prediction(result, wav_dir, output_dir, f'train_vcv_{i+1}')

    if train_words:
        for i, result in enumerate(train_words[:2]):
            plot_example_prediction(result, wav_dir, output_dir, f'train_word_{i+1}')

    # Save metrics to JSON
    metrics_summary = {
        'test_samples': len(test_results),
        'total_predictions': sum(len(r['pred_landmarks']) for r in test_results),
        'total_ground_truth': sum(len(r['true_landmarks']) for r in test_results),
        'precision_20ms': {},
        'recall_20ms': {},
        'f1_20ms': {},
        'mean_distance_ms': {}
    }

    for cls_name in LANDMARK_NAMES[1:]:
        stats = precision_by_tol[20][cls_name]
        tp, fp, fn = stats['tp'], stats['fp'], stats['fn']

        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0

        metrics_summary['precision_20ms'][cls_name] = p
        metrics_summary['recall_20ms'][cls_name] = r
        metrics_summary['f1_20ms'][cls_name] = f

        if cls_name in distances and distances[cls_name]:
            metrics_summary['mean_distance_ms'][cls_name] = np.mean(distances[cls_name])

    metrics_summary['macro_f1_20ms'] = float(np.mean(list(metrics_summary['f1_20ms'].values())))
    metrics_summary['macro_precision_20ms'] = float(np.mean(list(metrics_summary['precision_20ms'].values())))
    metrics_summary['macro_recall_20ms'] = float(np.mean(list(metrics_summary['recall_20ms'].values())))

    # Record the operating point actually used
    metrics_summary['split'] = args.split
    metrics_summary['applied_thresholds'] = {
        IDX_TO_LANDMARK.get(k, str(k)): v for k, v in per_class_thresholds.items()
    }
    if threshold_results is not None:
        metrics_summary['optimal_thresholds'] = {
            'global': threshold_results['global']['threshold'],
            'global_f1': threshold_results['global']['f1'],
            'per_class': {k: v['threshold'] for k, v in threshold_results['per_class'].items()}
        }

    with open(output_dir / 'metrics_summary.json', 'w') as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"\n{'='*60}")
    print("EVALUATION COMPLETE")
    print(f"{'='*60}")
    print(f"All outputs saved to: {output_dir}")
    print(f"\nGenerated files:")
    for f in sorted(output_dir.glob('*.png')):
        print(f"  - {f.name}")
    print(f"  - metrics_summary.json")


if __name__ == '__main__':
    main()
