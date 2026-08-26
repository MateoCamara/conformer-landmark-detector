"""
Evaluation metrics for acoustic landmark detection.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from scipy.signal import find_peaks


# Landmark names
LANDMARK_NAMES = ['background', 'V', 'G', 'Sc', 'Sr', 'Fc', 'Fr', 'Nc', 'Nr']

# Per-class tolerance windows (in ms) for landmark detection
TOLERANCE_MS = {
    'V': 30,   # Vowels have more tolerance
    'G': 25,
    'Sc': 15,
    'Sr': 15,
    'Fc': 20,
    'Fr': 20,
    'Nc': 15,
    'Nr': 15
}


def compute_frame_counts(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    num_classes: int = 9
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """
    Compute per-class tp/fp/fn frame counts for a batch.

    Returns:
        (tp, fp, fn) arrays of shape (num_classes,), plus (correct, total) frames
    """
    # Handle soft labels
    if targets.dim() == 3:
        targets = targets.argmax(dim=-1)

    predictions = predictions.view(-1)
    targets = targets.view(-1)

    if mask is not None:
        mask = mask.view(-1).bool()
        predictions = predictions[mask]
        targets = targets[mask]

    predictions = predictions.cpu().numpy()
    targets = targets.cpu().numpy()

    tp = np.zeros(num_classes, dtype=np.int64)
    fp = np.zeros(num_classes, dtype=np.int64)
    fn = np.zeros(num_classes, dtype=np.int64)

    for cls in range(num_classes):
        tp[cls] = ((predictions == cls) & (targets == cls)).sum()
        fp[cls] = ((predictions == cls) & (targets != cls)).sum()
        fn[cls] = ((predictions != cls) & (targets == cls)).sum()

    correct = int((predictions == targets).sum())
    total = int(len(targets))

    return tp, fp, fn, correct, total


def _metrics_from_counts(
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    correct: int,
    total: int,
    class_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """Turn accumulated per-class counts into the standard metrics dict."""
    if class_names is None:
        class_names = LANDMARK_NAMES

    num_classes = len(tp)
    metrics = {'accuracy': correct / total if total > 0 else 0.0}

    per_class_precision = []
    per_class_recall = []
    per_class_f1 = []

    for cls in range(num_classes):
        precision = tp[cls] / (tp[cls] + fp[cls] + 1e-9)
        recall = tp[cls] / (tp[cls] + fn[cls] + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)

        class_name = class_names[cls] if cls < len(class_names) else str(cls)
        metrics[f'precision_{class_name}'] = precision
        metrics[f'recall_{class_name}'] = recall
        metrics[f'f1_{class_name}'] = f1

        if cls > 0:  # Exclude background for macro averages
            per_class_precision.append(precision)
            per_class_recall.append(recall)
            per_class_f1.append(f1)

    metrics['macro_precision'] = np.mean(per_class_precision)
    metrics['macro_recall'] = np.mean(per_class_recall)
    metrics['macro_f1'] = np.mean(per_class_f1)

    return metrics


def compute_frame_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    num_classes: int = 9,
    class_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Compute frame-level classification metrics.

    Args:
        predictions: Predicted class indices (batch, seq_len)
        targets: Target class indices (batch, seq_len) or soft labels (batch, seq_len, num_classes)
        mask: Optional mask for valid frames
        num_classes: Number of classes
        class_names: Optional class names (index-aligned); defaults to LANDMARK_NAMES

    Returns:
        Dictionary of metrics
    """
    tp, fp, fn, correct, total = compute_frame_counts(predictions, targets, mask, num_classes)
    return _metrics_from_counts(tp, fp, fn, correct, total, class_names)


def extract_landmarks_from_probs(
    probs: torch.Tensor,
    frame_shift_ms: float = 10.0,
    threshold: float = 0.5,
    min_distance_frames: int = 5,
    prominence: float = 0.2
) -> List[List[Tuple[float, int, float]]]:
    """
    Extract landmark predictions from probability outputs.

    Uses peak detection on probability curves.

    Args:
        probs: Probability tensor (batch, seq_len, num_classes)
        frame_shift_ms: Frame shift in milliseconds
        threshold: Minimum probability threshold
        min_distance_frames: Minimum distance between peaks
        prominence: Minimum peak prominence

    Returns:
        List of landmark lists for each batch item
        Each landmark is (time_sec, class_idx, confidence)
    """
    batch_size, seq_len, num_classes = probs.shape
    probs = probs.cpu().numpy()

    all_landmarks = []

    for b in range(batch_size):
        landmarks = []

        for cls in range(1, num_classes):  # Skip background
            cls_probs = probs[b, :, cls]

            # Find peaks
            peaks, properties = find_peaks(
                cls_probs,
                height=threshold,
                distance=min_distance_frames,
                prominence=prominence
            )

            for peak in peaks:
                time_sec = peak * frame_shift_ms / 1000.0
                confidence = cls_probs[peak]
                landmarks.append((time_sec, cls, float(confidence)))

        # Sort by time
        landmarks.sort(key=lambda x: x[0])
        all_landmarks.append(landmarks)

    return all_landmarks


def compute_landmark_metrics(
    predicted_landmarks: List[List[Tuple[float, int, float]]],
    target_landmarks: List[List[Tuple[float, int]]],
    tolerance_ms: Optional[Dict[str, float]] = None,
    num_classes: int = 9,
    class_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Compute landmark-level detection metrics with tolerance windows.

    Args:
        predicted_landmarks: List of (time, class_idx, confidence) tuples per sample
        target_landmarks: List of (time, class_idx) tuples per sample
        tolerance_ms: Per-class tolerance windows in milliseconds
        class_names: Optional class names (index-aligned); defaults to LANDMARK_NAMES

    Returns:
        Dictionary of metrics including per-class precision, recall, F1
    """
    if tolerance_ms is None:
        tolerance_ms = TOLERANCE_MS
    if class_names is None:
        class_names = LANDMARK_NAMES

    # Convert class index to name for tolerance lookup
    def get_tolerance(cls_idx):
        cls_name = class_names[cls_idx] if cls_idx < len(class_names) else 'V'
        return tolerance_ms.get(cls_name, 20) / 1000.0  # Convert to seconds

    # Track per-class counts
    tp = defaultdict(int)  # True positives
    fp = defaultdict(int)  # False positives
    fn = defaultdict(int)  # False negatives

    for pred_lms, target_lms in zip(predicted_landmarks, target_landmarks):
        # Track which targets have been matched
        matched_targets = set()

        # For each prediction, find best matching target
        for pred_time, pred_cls, _ in pred_lms:
            tolerance = get_tolerance(pred_cls)

            best_match = None
            best_dist = float('inf')

            for i, (target_time, target_cls) in enumerate(target_lms):
                if i in matched_targets:
                    continue
                if target_cls != pred_cls:
                    continue

                dist = abs(pred_time - target_time)
                if dist <= tolerance and dist < best_dist:
                    best_match = i
                    best_dist = dist

            if best_match is not None:
                tp[pred_cls] += 1
                matched_targets.add(best_match)
            else:
                fp[pred_cls] += 1

        # Count unmatched targets as false negatives
        for i, (_, target_cls) in enumerate(target_lms):
            if i not in matched_targets:
                fn[target_cls] += 1

    # Compute metrics
    metrics = {}
    per_class_precision = []
    per_class_recall = []
    per_class_f1 = []

    for cls in range(1, num_classes):  # Skip background
        cls_name = class_names[cls] if cls < len(class_names) else str(cls)

        precision = tp[cls] / (tp[cls] + fp[cls] + 1e-9)
        recall = tp[cls] / (tp[cls] + fn[cls] + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)

        metrics[f'landmark_precision_{cls_name}'] = precision
        metrics[f'landmark_recall_{cls_name}'] = recall
        metrics[f'landmark_f1_{cls_name}'] = f1
        metrics[f'landmark_tp_{cls_name}'] = tp[cls]
        metrics[f'landmark_fp_{cls_name}'] = fp[cls]
        metrics[f'landmark_fn_{cls_name}'] = fn[cls]

        per_class_precision.append(precision)
        per_class_recall.append(recall)
        per_class_f1.append(f1)

    # Macro averages
    metrics['landmark_macro_precision'] = np.mean(per_class_precision)
    metrics['landmark_macro_recall'] = np.mean(per_class_recall)
    metrics['landmark_macro_f1'] = np.mean(per_class_f1)

    # Overall counts
    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())

    metrics['landmark_overall_precision'] = total_tp / (total_tp + total_fp + 1e-9)
    metrics['landmark_overall_recall'] = total_tp / (total_tp + total_fn + 1e-9)
    metrics['landmark_overall_f1'] = 2 * metrics['landmark_overall_precision'] * metrics['landmark_overall_recall'] / \
                                     (metrics['landmark_overall_precision'] + metrics['landmark_overall_recall'] + 1e-9)

    return metrics


class MetricTracker:
    """
    Accumulate frame-level confusion counts across batches and compute
    globally-aggregated metrics at the end of an epoch.

    (Averaging per-batch F1 scores is not the same as global F1; this tracker
    accumulates tp/fp/fn instead and derives metrics from the totals.)
    """

    def __init__(self, num_classes: int = 9, class_names: Optional[List[str]] = None):
        self.num_classes = num_classes
        self.class_names = class_names
        self.reset()

    def reset(self):
        self.tp = np.zeros(self.num_classes, dtype=np.int64)
        self.fp = np.zeros(self.num_classes, dtype=np.int64)
        self.fn = np.zeros(self.num_classes, dtype=np.int64)
        self.correct = 0
        self.total = 0

    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """Accumulate counts from a batch; returns this batch's metrics."""
        tp, fp, fn, correct, total = compute_frame_counts(
            predictions, targets, mask, self.num_classes
        )
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.correct += correct
        self.total += total
        return _metrics_from_counts(tp, fp, fn, correct, total, self.class_names)

    def compute(self) -> Dict[str, float]:
        """Compute metrics from globally accumulated counts."""
        return _metrics_from_counts(
            self.tp, self.fp, self.fn, self.correct, self.total, self.class_names
        )


if __name__ == '__main__':
    # Test metrics
    print("Testing evaluation metrics...")

    # Test frame-level metrics
    print("\n1. Frame-level metrics:")
    batch_size = 4
    seq_len = 100
    num_classes = 9

    predictions = torch.randint(0, num_classes, (batch_size, seq_len))
    targets = torch.randint(0, num_classes, (batch_size, seq_len))
    mask = torch.ones(batch_size, seq_len)

    metrics = compute_frame_metrics(predictions, targets, mask, num_classes)
    print(f"   Accuracy: {metrics['accuracy']:.4f}")
    print(f"   Macro F1: {metrics['macro_f1']:.4f}")

    # Test landmark-level metrics
    print("\n2. Landmark-level metrics:")
    pred_landmarks = [
        [(0.1, 1, 0.9), (0.25, 3, 0.8), (0.3, 4, 0.85), (0.5, 1, 0.7)],
        [(0.15, 1, 0.95), (0.4, 5, 0.6)]
    ]
    target_landmarks = [
        [(0.1, 1), (0.24, 3), (0.31, 4), (0.52, 1)],
        [(0.14, 1), (0.38, 5), (0.6, 6)]
    ]

    metrics = compute_landmark_metrics(pred_landmarks, target_landmarks)
    print(f"   Overall Precision: {metrics['landmark_overall_precision']:.4f}")
    print(f"   Overall Recall: {metrics['landmark_overall_recall']:.4f}")
    print(f"   Overall F1: {metrics['landmark_overall_f1']:.4f}")

    # Test peak detection
    print("\n3. Peak detection:")
    probs = torch.zeros(1, 50, 9)
    probs[0, 10, 1] = 0.9  # V at frame 10
    probs[0, 25, 3] = 0.8  # Sc at frame 25
    probs[0, 30, 4] = 0.85  # Sr at frame 30

    landmarks = extract_landmarks_from_probs(probs, threshold=0.5)
    print(f"   Detected landmarks: {landmarks[0]}")
