"""
Comprehensive evaluation for landmark detection models.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import json
from tqdm import tqdm

from .post_processing import LandmarkPostProcessor, extract_landmarks_from_probs
from ..training.metrics import compute_frame_metrics, compute_landmark_metrics, LANDMARK_NAMES, TOLERANCE_MS


class LandmarkEvaluator:
    """
    Comprehensive evaluator for landmark detection models.

    Computes frame-level and landmark-level metrics with per-class analysis.
    """

    def __init__(
        self,
        model: nn.Module,
        data_loader: DataLoader,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        frame_shift_ms: float = 10.0,
        detection_threshold: float = 0.5,
        tolerance_ms: Optional[Dict[str, float]] = None,
        num_classes: int = 9
    ):
        """
        Initialize evaluator.

        Args:
            model: Trained model
            data_loader: Test data loader
            device: Device to run on
            frame_shift_ms: Frame shift for landmark extraction
            detection_threshold: Threshold for peak detection
            tolerance_ms: Per-class tolerance windows for evaluation
            num_classes: Number of classes (including background)
        """
        self.model = model.to(device)
        self.data_loader = data_loader
        self.device = device
        self.frame_shift_ms = frame_shift_ms
        self.detection_threshold = detection_threshold
        self.tolerance_ms = tolerance_ms or TOLERANCE_MS
        self.num_classes = num_classes

        # Post-processor
        self.post_processor = LandmarkPostProcessor(
            frame_shift_ms=frame_shift_ms,
            threshold=detection_threshold
        )

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """
        Run full evaluation.

        Returns:
            Dictionary with all metrics
        """
        self.model.eval()

        all_predictions = []
        all_targets = []
        all_masks = []
        all_pred_landmarks = []
        all_target_landmarks = []

        print("Running evaluation...")

        for features, labels, masks in tqdm(self.data_loader):
            features = features.to(self.device)
            labels = labels.to(self.device)
            masks = masks.to(self.device)

            # Forward pass
            logits = self.model(features, masks)
            probs = torch.softmax(logits, dim=-1)
            predictions = logits.argmax(dim=-1)

            # Store frame-level results
            all_predictions.append(predictions.cpu())
            all_targets.append(labels.cpu())
            all_masks.append(masks.cpu())

            # Extract landmarks from predictions
            pred_lms = self.post_processor(probs)
            all_pred_landmarks.extend(pred_lms)

            # Extract ground truth landmarks from labels
            target_lms = self._extract_target_landmarks(labels, masks)
            all_target_landmarks.extend(target_lms)

        # Concatenate frame-level results
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        all_masks = torch.cat(all_masks, dim=0)

        # Compute frame-level metrics
        frame_metrics = compute_frame_metrics(
            all_predictions,
            all_targets,
            all_masks,
            num_classes=self.num_classes
        )

        # Compute landmark-level metrics
        landmark_metrics = compute_landmark_metrics(
            all_pred_landmarks,
            all_target_landmarks,
            self.tolerance_ms,
            num_classes=self.num_classes
        )

        # Combine metrics
        metrics = {**frame_metrics, **landmark_metrics}

        # Add summary
        metrics['total_samples'] = len(all_pred_landmarks)
        metrics['total_predictions'] = sum(len(lms) for lms in all_pred_landmarks)
        metrics['total_ground_truth'] = sum(len(lms) for lms in all_target_landmarks)

        return metrics

    def _extract_target_landmarks(
        self,
        labels: torch.Tensor,
        masks: torch.Tensor
    ) -> List[List[Tuple[float, int]]]:
        """Extract ground truth landmarks from label tensors."""
        batch_size = labels.shape[0]
        all_landmarks = []

        for b in range(batch_size):
            landmarks = []

            if labels.dim() == 3:
                # Soft labels - find peaks
                for cls in range(1, labels.shape[2]):
                    cls_probs = labels[b, :, cls].cpu().numpy()
                    mask = masks[b].cpu().numpy()

                    # Find local maxima above threshold
                    for i in range(1, len(cls_probs) - 1):
                        if mask[i] == 0:
                            continue
                        if (cls_probs[i] > 0.5 and
                            cls_probs[i] > cls_probs[i-1] and
                            cls_probs[i] > cls_probs[i+1]):
                            time_sec = i * self.frame_shift_ms / 1000.0
                            landmarks.append((time_sec, cls))
            else:
                # Hard labels - find transitions
                label_seq = labels[b].cpu().numpy()
                mask = masks[b].cpu().numpy()

                for i in range(len(label_seq)):
                    if mask[i] == 0:
                        continue
                    cls = label_seq[i]
                    if cls > 0:
                        # Check if it's start of a landmark region
                        if i == 0 or label_seq[i-1] != cls:
                            time_sec = i * self.frame_shift_ms / 1000.0
                            landmarks.append((time_sec, int(cls)))

            landmarks.sort(key=lambda x: x[0])
            all_landmarks.append(landmarks)

        return all_landmarks

    def evaluate_per_category(self) -> Dict[str, Dict[str, float]]:
        """
        Evaluate performance per landmark category.

        Returns:
            Dictionary with metrics per category (Vowel, Glide, Stop, Fricative, Nasal)
        """
        metrics = self.evaluate()

        categories = {
            'Vowel': ['V'],
            'Glide': ['G'],
            'Stop': ['Sc', 'Sr'],
            'Fricative': ['Fc', 'Fr'],
            'Nasal': ['Nc', 'Nr']
        }

        per_category = {}

        for cat_name, landmarks in categories.items():
            cat_metrics = {}

            # Frame-level
            precisions = []
            recalls = []
            f1s = []

            for lm in landmarks:
                p_key = f'precision_{lm}'
                r_key = f'recall_{lm}'
                f1_key = f'f1_{lm}'

                if p_key in metrics:
                    precisions.append(metrics[p_key])
                if r_key in metrics:
                    recalls.append(metrics[r_key])
                if f1_key in metrics:
                    f1s.append(metrics[f1_key])

            if precisions:
                cat_metrics['frame_precision'] = np.mean(precisions)
            if recalls:
                cat_metrics['frame_recall'] = np.mean(recalls)
            if f1s:
                cat_metrics['frame_f1'] = np.mean(f1s)

            # Landmark-level
            lm_precisions = []
            lm_recalls = []
            lm_f1s = []

            for lm in landmarks:
                p_key = f'landmark_precision_{lm}'
                r_key = f'landmark_recall_{lm}'
                f1_key = f'landmark_f1_{lm}'

                if p_key in metrics:
                    lm_precisions.append(metrics[p_key])
                if r_key in metrics:
                    lm_recalls.append(metrics[r_key])
                if f1_key in metrics:
                    lm_f1s.append(metrics[f1_key])

            if lm_precisions:
                cat_metrics['landmark_precision'] = np.mean(lm_precisions)
            if lm_recalls:
                cat_metrics['landmark_recall'] = np.mean(lm_recalls)
            if lm_f1s:
                cat_metrics['landmark_f1'] = np.mean(lm_f1s)

            per_category[cat_name] = cat_metrics

        return per_category

    def print_report(self, metrics: Optional[Dict[str, float]] = None):
        """Print a formatted evaluation report."""
        if metrics is None:
            metrics = self.evaluate()

        print("\n" + "=" * 70)
        print("LANDMARK DETECTION EVALUATION REPORT")
        print("=" * 70)

        # Summary
        print("\n--- Summary ---")
        print(f"Total samples: {metrics.get('total_samples', 'N/A')}")
        print(f"Total predictions: {metrics.get('total_predictions', 'N/A')}")
        print(f"Total ground truth: {metrics.get('total_ground_truth', 'N/A')}")

        # Overall metrics
        print("\n--- Overall Metrics ---")
        print(f"Frame-level accuracy: {metrics.get('accuracy', 0):.4f}")
        print(f"Frame-level macro F1: {metrics.get('macro_f1', 0):.4f}")
        print(f"Landmark-level macro F1: {metrics.get('landmark_macro_f1', 0):.4f}")
        print(f"Landmark-level overall F1: {metrics.get('landmark_overall_f1', 0):.4f}")

        # Per-class frame-level
        print("\n--- Frame-Level Per-Class Metrics ---")
        print(f"{'Class':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
        print("-" * 48)

        for lm in LANDMARK_NAMES[1:]:  # Skip background
            p = metrics.get(f'precision_{lm}', 0)
            r = metrics.get(f'recall_{lm}', 0)
            f1 = metrics.get(f'f1_{lm}', 0)
            print(f"{lm:<12} {p:<12.4f} {r:<12.4f} {f1:<12.4f}")

        # Per-class landmark-level
        print("\n--- Landmark-Level Per-Class Metrics ---")
        print(f"{'Class':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'TP/FP/FN'}")
        print("-" * 70)

        for lm in LANDMARK_NAMES[1:]:
            p = metrics.get(f'landmark_precision_{lm}', 0)
            r = metrics.get(f'landmark_recall_{lm}', 0)
            f1 = metrics.get(f'landmark_f1_{lm}', 0)
            tp = metrics.get(f'landmark_tp_{lm}', 0)
            fp = metrics.get(f'landmark_fp_{lm}', 0)
            fn = metrics.get(f'landmark_fn_{lm}', 0)
            print(f"{lm:<12} {p:<12.4f} {r:<12.4f} {f1:<12.4f} {tp}/{fp}/{fn}")

        print("\n" + "=" * 70)

    def save_report(self, filepath: str, metrics: Optional[Dict[str, float]] = None):
        """Save evaluation report to JSON file."""
        if metrics is None:
            metrics = self.evaluate()

        # Convert numpy types to Python types
        serializable = {}
        for k, v in metrics.items():
            if isinstance(v, (np.floating, np.integer)):
                serializable[k] = float(v)
            else:
                serializable[k] = v

        with open(filepath, 'w') as f:
            json.dump(serializable, f, indent=2)


def cross_validation_evaluate(
    model_class,
    model_kwargs: dict,
    folds: List[Tuple[List[str], List[str]]],
    dataset_class,
    dataset_kwargs: dict,
    device: str = 'cuda'
) -> Dict[str, float]:
    """
    Run cross-validation evaluation.

    Args:
        model_class: Model class to instantiate
        model_kwargs: Model constructor arguments
        folds: List of (train_stems, val_stems) tuples
        dataset_class: Dataset class
        dataset_kwargs: Dataset constructor arguments
        device: Device to use

    Returns:
        Averaged metrics across folds
    """
    all_fold_metrics = []

    for fold_idx, (train_stems, val_stems) in enumerate(folds):
        print(f"\n=== Fold {fold_idx + 1}/{len(folds)} ===")

        # This would require training the model per fold
        # For now, just return placeholder
        pass

    # Average metrics
    if not all_fold_metrics:
        return {}

    avg_metrics = {}
    for key in all_fold_metrics[0].keys():
        values = [m[key] for m in all_fold_metrics if key in m]
        avg_metrics[key] = np.mean(values)
        avg_metrics[f'{key}_std'] = np.std(values)

    return avg_metrics


if __name__ == '__main__':
    print("Evaluator module loaded successfully.")
