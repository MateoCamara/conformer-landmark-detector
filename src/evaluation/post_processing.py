"""
Post-processing for landmark detection predictions.

Converts model outputs to discrete landmark predictions.
"""

import torch
import numpy as np
from scipy.signal import find_peaks
from typing import List, Tuple, Optional, Dict


def peak_detection(
    signal: np.ndarray,
    threshold: float = 0.5,
    min_distance: int = 5,
    prominence: float = 0.2
) -> Tuple[np.ndarray, Dict]:
    """
    Detect peaks in a 1D signal.

    Args:
        signal: 1D numpy array
        threshold: Minimum height for peaks
        min_distance: Minimum distance between peaks (in samples)
        prominence: Minimum prominence of peaks

    Returns:
        Tuple of (peak_indices, properties_dict)
    """
    peaks, properties = find_peaks(
        signal,
        height=threshold,
        distance=min_distance,
        prominence=prominence
    )

    return peaks, properties


def extract_landmarks_from_probs(
    probs: torch.Tensor,
    frame_shift_ms: float = 10.0,
    threshold: float = 0.5,
    min_distance_frames: int = 5,
    prominence: float = 0.2,
    per_class_threshold: Optional[Dict[int, float]] = None
) -> List[List[Tuple[float, int, float]]]:
    """
    Extract landmark predictions from probability outputs using peak detection.

    Args:
        probs: Probability tensor of shape (batch, seq_len, num_classes)
        frame_shift_ms: Frame shift in milliseconds
        threshold: Default minimum probability threshold
        min_distance_frames: Minimum distance between peaks in frames
        prominence: Minimum peak prominence
        per_class_threshold: Optional per-class thresholds

    Returns:
        List of landmark lists for each batch item.
        Each landmark is (time_sec, class_idx, confidence)
    """
    if isinstance(probs, torch.Tensor):
        probs = probs.cpu().numpy()

    batch_size, seq_len, num_classes = probs.shape

    all_landmarks = []

    for b in range(batch_size):
        landmarks = []

        for cls in range(1, num_classes):  # Skip background (class 0)
            cls_probs = probs[b, :, cls]

            # Get threshold for this class
            if per_class_threshold is not None and cls in per_class_threshold:
                cls_threshold = per_class_threshold[cls]
            else:
                cls_threshold = threshold

            # Detect peaks
            peaks, properties = peak_detection(
                cls_probs,
                threshold=cls_threshold,
                min_distance=min_distance_frames,
                prominence=prominence
            )

            # Convert to landmarks
            for peak_idx in peaks:
                time_sec = peak_idx * frame_shift_ms / 1000.0
                confidence = float(cls_probs[peak_idx])
                landmarks.append((time_sec, cls, confidence))

        # Sort by time
        landmarks.sort(key=lambda x: x[0])
        all_landmarks.append(landmarks)

    return all_landmarks


def non_maximum_suppression(
    landmarks: List[Tuple[float, int, float]],
    window_sec: float = 0.02
) -> List[Tuple[float, int, float]]:
    """
    Apply non-maximum suppression to remove duplicate detections.

    Args:
        landmarks: List of (time_sec, class_idx, confidence) tuples
        window_sec: Window size for NMS in seconds

    Returns:
        Filtered landmarks
    """
    if len(landmarks) == 0:
        return landmarks

    # Sort by confidence (descending)
    sorted_lms = sorted(landmarks, key=lambda x: x[2], reverse=True)

    kept = []
    suppressed = set()

    for i, (time_i, cls_i, conf_i) in enumerate(sorted_lms):
        if i in suppressed:
            continue

        kept.append((time_i, cls_i, conf_i))

        # Suppress nearby landmarks of the same class
        for j in range(i + 1, len(sorted_lms)):
            if j in suppressed:
                continue

            time_j, cls_j, _ = sorted_lms[j]

            if cls_i == cls_j and abs(time_i - time_j) < window_sec:
                suppressed.add(j)

    # Sort by time
    kept.sort(key=lambda x: x[0])
    return kept


def smooth_probabilities(
    probs: np.ndarray,
    window_size: int = 3,
    method: str = 'mean'
) -> np.ndarray:
    """
    Smooth probability curves before peak detection.

    Args:
        probs: Probability array of shape (seq_len, num_classes)
        window_size: Smoothing window size
        method: 'mean' or 'gaussian'

    Returns:
        Smoothed probabilities
    """
    from scipy.ndimage import uniform_filter1d, gaussian_filter1d

    smoothed = np.zeros_like(probs)

    for cls in range(probs.shape[1]):
        if method == 'mean':
            smoothed[:, cls] = uniform_filter1d(probs[:, cls], window_size)
        elif method == 'gaussian':
            sigma = window_size / 2.0
            smoothed[:, cls] = gaussian_filter1d(probs[:, cls], sigma)
        else:
            smoothed[:, cls] = probs[:, cls]

    return smoothed


def merge_adjacent_landmarks(
    landmarks: List[Tuple[float, int, float]],
    max_gap_sec: float = 0.03
) -> List[Tuple[float, int, float]]:
    """
    Merge adjacent landmarks of the same type.

    Args:
        landmarks: List of (time_sec, class_idx, confidence) tuples
        max_gap_sec: Maximum gap to merge

    Returns:
        Merged landmarks
    """
    if len(landmarks) == 0:
        return landmarks

    # Sort by time
    sorted_lms = sorted(landmarks, key=lambda x: x[0])

    merged = []
    current_group = [sorted_lms[0]]

    for i in range(1, len(sorted_lms)):
        time_i, cls_i, conf_i = sorted_lms[i]
        time_prev, cls_prev, _ = sorted_lms[i - 1]

        # Check if should merge
        if cls_i == cls_prev and (time_i - time_prev) <= max_gap_sec:
            current_group.append(sorted_lms[i])
        else:
            # Finalize current group
            if current_group:
                # Take the highest confidence detection
                best = max(current_group, key=lambda x: x[2])
                merged.append(best)

            current_group = [sorted_lms[i]]

    # Don't forget the last group
    if current_group:
        best = max(current_group, key=lambda x: x[2])
        merged.append(best)

    return merged


class LandmarkPostProcessor:
    """
    Post-processor for landmark detection.

    Combines peak detection, smoothing, and NMS.
    """

    def __init__(
        self,
        frame_shift_ms: float = 10.0,
        threshold: float = 0.5,
        per_class_threshold: Optional[Dict[int, float]] = None,
        min_distance_frames: int = 5,
        prominence: float = 0.2,
        smooth_window: int = 0,
        nms_window_sec: float = 0.0
    ):
        """
        Initialize post-processor.

        Args:
            frame_shift_ms: Frame shift in milliseconds
            threshold: Default detection threshold
            per_class_threshold: Per-class thresholds
            min_distance_frames: Minimum peak distance
            prominence: Minimum peak prominence
            smooth_window: Smoothing window (0 = no smoothing)
            nms_window_sec: NMS window (0 = no NMS)
        """
        self.frame_shift_ms = frame_shift_ms
        self.threshold = threshold
        self.per_class_threshold = per_class_threshold
        self.min_distance_frames = min_distance_frames
        self.prominence = prominence
        self.smooth_window = smooth_window
        self.nms_window_sec = nms_window_sec

    def __call__(
        self,
        probs: torch.Tensor
    ) -> List[List[Tuple[float, int, float]]]:
        """
        Process probability outputs to landmarks.

        Args:
            probs: (batch, seq_len, num_classes) probability tensor

        Returns:
            List of landmark lists
        """
        if isinstance(probs, torch.Tensor):
            probs = probs.cpu().numpy()

        batch_size = probs.shape[0]
        all_landmarks = []

        for b in range(batch_size):
            batch_probs = probs[b]

            # Smooth if requested
            if self.smooth_window > 0:
                batch_probs = smooth_probabilities(batch_probs, self.smooth_window)

            # Extract landmarks
            landmarks = self._extract_batch_landmarks(batch_probs)

            # Apply NMS if requested
            if self.nms_window_sec > 0:
                landmarks = non_maximum_suppression(landmarks, self.nms_window_sec)

            all_landmarks.append(landmarks)

        return all_landmarks

    def _extract_batch_landmarks(
        self,
        probs: np.ndarray
    ) -> List[Tuple[float, int, float]]:
        """Extract landmarks from single batch item."""
        seq_len, num_classes = probs.shape
        landmarks = []

        for cls in range(1, num_classes):
            cls_probs = probs[:, cls]

            # Get threshold
            if self.per_class_threshold and cls in self.per_class_threshold:
                cls_threshold = self.per_class_threshold[cls]
            else:
                cls_threshold = self.threshold

            # Detect peaks
            peaks, _ = peak_detection(
                cls_probs,
                threshold=cls_threshold,
                min_distance=self.min_distance_frames,
                prominence=self.prominence
            )

            for peak_idx in peaks:
                time_sec = peak_idx * self.frame_shift_ms / 1000.0
                confidence = float(cls_probs[peak_idx])
                landmarks.append((time_sec, cls, confidence))

        # Sort by time
        landmarks.sort(key=lambda x: x[0])
        return landmarks


if __name__ == '__main__':
    # Test post-processing
    print("Testing post-processing...")

    # Create dummy probabilities
    probs = np.zeros((100, 9))
    probs[:, 0] = 0.9  # Background

    # Add some landmark peaks
    probs[10, 1] = 0.9  # V at frame 10
    probs[9:12, 0] = 0.1

    probs[25, 3] = 0.85  # Sc at frame 25
    probs[24:27, 0] = 0.15

    probs[30, 4] = 0.8  # Sr at frame 30
    probs[29:32, 0] = 0.2

    probs[50, 1] = 0.75  # V at frame 50
    probs[49:52, 0] = 0.25

    # Test peak detection
    print("\n1. Peak detection:")
    peaks, props = peak_detection(probs[:, 1], threshold=0.5)
    print(f"   V peaks at frames: {peaks}")

    # Test landmark extraction
    print("\n2. Landmark extraction:")
    probs_tensor = torch.from_numpy(probs).unsqueeze(0)
    landmarks = extract_landmarks_from_probs(probs_tensor, threshold=0.5)
    print(f"   Detected landmarks: {landmarks[0]}")

    # Test post-processor
    print("\n3. LandmarkPostProcessor:")
    processor = LandmarkPostProcessor(threshold=0.5, smooth_window=3)
    landmarks = processor(probs_tensor)
    print(f"   Processed landmarks: {landmarks[0]}")
