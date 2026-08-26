"""
Audio preprocessing for acoustic landmark detection.

Handles audio loading, resampling, and mel-spectrogram extraction.
"""

import torch
import torchaudio
import torchaudio.transforms as T
import numpy as np
from typing import Tuple, Optional, Union
from pathlib import Path


# Canonical per-class Gaussian sigmas for soft labels (ms), keyed by landmark name.
# Single source of truth: real and synthetic pipelines must both use these values.
SIGMA_MS = {
    'V': 20, 'G': 15,
    'Sc': 10, 'Sr': 10,
    'Fc': 12, 'Fr': 12,
    'Nc': 10, 'Nr': 10
}

# Same table keyed by class index (background=0 has no sigma).
SIGMA_MS_BY_IDX = {
    1: SIGMA_MS['V'], 2: SIGMA_MS['G'],
    3: SIGMA_MS['Sc'], 4: SIGMA_MS['Sr'],
    5: SIGMA_MS['Fc'], 6: SIGMA_MS['Fr'],
    7: SIGMA_MS['Nc'], 8: SIGMA_MS['Nr']
}


class MelSpectrogramExtractor:
    """
    Extract mel-spectrograms from audio files.

    Designed for landmark detection with 10ms frame resolution.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 400,  # 25ms at 16kHz
        hop_length: int = 160,  # 10ms at 16kHz
        f_min: float = 0.0,
        f_max: float = 8000.0,
        normalize: bool = True,
        log_mel: bool = True
    ):
        """
        Initialize mel-spectrogram extractor.

        Args:
            sample_rate: Target sample rate (audio will be resampled)
            n_mels: Number of mel frequency bins
            n_fft: FFT window size in samples
            hop_length: Hop length in samples (determines frame rate)
            f_min: Minimum frequency for mel filterbank
            f_max: Maximum frequency for mel filterbank
            normalize: Whether to normalize per utterance
            log_mel: Whether to apply log compression
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.f_min = f_min
        self.f_max = f_max
        self.normalize = normalize
        self.log_mel = log_mel

        # Frame rate in frames per second
        self.frame_rate = sample_rate / hop_length
        # Frame shift in seconds
        self.frame_shift = hop_length / sample_rate

        # Mel spectrogram transform
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=2.0  # Power spectrogram
        )

        # Resampler cache (lazy initialization)
        self._resamplers = {}

    def _get_resampler(self, orig_sr: int) -> T.Resample:
        """Get or create a resampler for the given original sample rate."""
        if orig_sr not in self._resamplers:
            self._resamplers[orig_sr] = T.Resample(orig_sr, self.sample_rate)
        return self._resamplers[orig_sr]

    def load_audio(self, filepath: Union[str, Path]) -> Tuple[torch.Tensor, int]:
        """
        Load audio file and resample to target sample rate.

        Args:
            filepath: Path to audio file

        Returns:
            Tuple of (waveform tensor, sample_rate)
        """
        import soundfile as sf
        # Use soundfile directly to avoid torchaudio backend issues
        data, orig_sr = sf.read(str(filepath), dtype='float32')
        # Convert to tensor with shape (channels, samples)
        waveform = torch.from_numpy(data)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        else:
            waveform = waveform.T  # (samples, channels) -> (channels, samples)

        # Convert stereo to mono if needed
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample if necessary
        if orig_sr != self.sample_rate:
            resampler = self._get_resampler(orig_sr)
            waveform = resampler(waveform)

        return waveform, self.sample_rate

    def extract(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract mel-spectrogram from waveform.

        Args:
            waveform: Audio waveform tensor of shape (1, time) or (time,)

        Returns:
            Mel-spectrogram of shape (time_frames, n_mels)
        """
        # Ensure 2D input
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        # Compute mel spectrogram
        mel_spec = self.mel_transform(waveform)  # (1, n_mels, time)

        # Apply log compression
        if self.log_mel:
            mel_spec = torch.log(mel_spec + 1e-9)

        # Remove batch dimension and transpose
        mel_spec = mel_spec.squeeze(0).transpose(0, 1)  # (time, n_mels)

        # Normalize per utterance
        if self.normalize:
            mean = mel_spec.mean()
            std = mel_spec.std()
            mel_spec = (mel_spec - mean) / (std + 1e-9)

        return mel_spec

    def extract_from_file(self, filepath: Union[str, Path]) -> torch.Tensor:
        """
        Load audio and extract mel-spectrogram.

        Args:
            filepath: Path to audio file

        Returns:
            Mel-spectrogram of shape (time_frames, n_mels)
        """
        waveform, _ = self.load_audio(filepath)
        return self.extract(waveform)

    def time_to_frame(self, time_sec: float) -> int:
        """Convert time in seconds to frame index."""
        return int(round(time_sec / self.frame_shift))

    def frame_to_time(self, frame_idx: int) -> float:
        """Convert frame index to time in seconds."""
        return frame_idx * self.frame_shift

    def get_num_frames(self, duration_sec: float) -> int:
        """Get number of frames for a given duration."""
        num_samples = int(duration_sec * self.sample_rate)
        return (num_samples - self.n_fft) // self.hop_length + 1

    @property
    def config(self) -> dict:
        """Return configuration dictionary."""
        return {
            'sample_rate': self.sample_rate,
            'n_mels': self.n_mels,
            'n_fft': self.n_fft,
            'hop_length': self.hop_length,
            'f_min': self.f_min,
            'f_max': self.f_max,
            'normalize': self.normalize,
            'log_mel': self.log_mel,
            'frame_rate': self.frame_rate,
            'frame_shift_ms': self.frame_shift * 1000
        }


def create_soft_labels(
    landmarks: list,
    num_frames: int,
    frame_shift_sec: float = 0.01,
    num_classes: int = 9,
    sigma_ms: Optional[dict] = None
) -> torch.Tensor:
    """
    Create soft labels with Gaussian weighting for landmark detection.

    Args:
        landmarks: List of (time_sec, class_idx) tuples
        num_frames: Number of output frames
        frame_shift_sec: Frame shift in seconds
        num_classes: Number of classes (including background)
        sigma_ms: Per-class sigma values in milliseconds

    Returns:
        Soft labels tensor of shape (num_frames, num_classes)
    """
    # Default sigma values based on landmark type tolerance
    if sigma_ms is None:
        sigma_ms = SIGMA_MS_BY_IDX

    # Initialize labels
    labels = torch.zeros(num_frames, num_classes)

    # Frame times
    frame_times = torch.arange(num_frames) * frame_shift_sec

    # Add Gaussian for each landmark
    for time_sec, class_idx in landmarks:
        if class_idx < 1 or class_idx >= num_classes:
            continue

        sigma_sec = sigma_ms.get(class_idx, 10) / 1000.0

        # Gaussian centered at landmark time
        gaussian = torch.exp(-((frame_times - time_sec) ** 2) / (2 * sigma_sec ** 2))

        # Take maximum (in case of overlapping landmarks)
        labels[:, class_idx] = torch.maximum(labels[:, class_idx], gaussian)

    # Background class is complement of all landmarks
    max_landmark_prob = labels[:, 1:].max(dim=1)[0]
    labels[:, 0] = 1 - max_landmark_prob

    # Normalize to sum to 1 (soft labels)
    labels = labels / (labels.sum(dim=1, keepdim=True) + 1e-9)

    return labels


def create_hard_labels(
    landmarks: list,
    num_frames: int,
    frame_shift_sec: float = 0.01,
    num_classes: int = 9,
    tolerance_frames: int = 1
) -> torch.Tensor:
    """
    Create hard (one-hot) labels for landmark detection.

    Args:
        landmarks: List of (time_sec, class_idx) tuples
        num_frames: Number of output frames
        frame_shift_sec: Frame shift in seconds
        num_classes: Number of classes (including background)
        tolerance_frames: Number of frames around landmark to mark as positive

    Returns:
        Hard labels tensor of shape (num_frames,) with class indices
    """
    labels = torch.zeros(num_frames, dtype=torch.long)  # Default to background (0)

    for time_sec, class_idx in landmarks:
        if class_idx < 1 or class_idx >= num_classes:
            continue

        # Convert time to frame index
        center_frame = int(round(time_sec / frame_shift_sec))

        # Mark frames within tolerance
        start_frame = max(0, center_frame - tolerance_frames)
        end_frame = min(num_frames, center_frame + tolerance_frames + 1)

        labels[start_frame:end_frame] = class_idx

    return labels


def pad_or_truncate(tensor: torch.Tensor, target_length: int, pad_value: float = 0.0) -> torch.Tensor:
    """
    Pad or truncate tensor to target length.

    Args:
        tensor: Input tensor of shape (length, features)
        target_length: Target length
        pad_value: Value to use for padding

    Returns:
        Tensor of shape (target_length, features)
    """
    current_length = tensor.shape[0]

    if current_length == target_length:
        return tensor

    elif current_length > target_length:
        # Truncate
        return tensor[:target_length]

    else:
        # Pad
        pad_size = target_length - current_length
        if tensor.dim() == 1:
            padding = torch.full((pad_size,), pad_value, dtype=tensor.dtype)
        else:
            padding = torch.full((pad_size, tensor.shape[1]), pad_value, dtype=tensor.dtype)
        return torch.cat([tensor, padding], dim=0)


def compute_class_weights(
    landmark_counts: dict,
    num_classes: int = 9,
    target_landmarks: list = None
) -> torch.Tensor:
    """
    Compute class weights inversely proportional to frequency.

    Args:
        landmark_counts: Dictionary mapping class names to counts
        num_classes: Total number of classes
        target_landmarks: Optional list of target landmarks for binary classification

    Returns:
        Class weights tensor of shape (num_classes,)
    """
    from src.data.textgrid_parser import LANDMARK_TO_IDX

    # Compute weights
    weights = torch.ones(num_classes)

    if target_landmarks:
        # Binary classification: background (0) vs target landmarks (1)
        target_count = sum(landmark_counts.get(lm, 0) for lm in target_landmarks)
        total = sum(landmark_counts.values())

        if target_count > 0:
            # Weight for target class (index 1)
            weights[1] = total / (2 * target_count)

        # Background weight (lower since it's most common)
        weights[0] = 0.1
    else:
        # Multi-class classification
        total = sum(landmark_counts.values())

        for lm_name, count in landmark_counts.items():
            if lm_name in LANDMARK_TO_IDX:
                idx = LANDMARK_TO_IDX[lm_name]
                if count > 0 and idx < num_classes:
                    # Inverse frequency weighting
                    weights[idx] = total / (num_classes * count)

        # Background weight (lower since it's most common)
        weights[0] = 0.1

    # Normalize so mean weight is 1
    weights = weights / weights.mean()

    return weights


if __name__ == '__main__':
    # Test the preprocessing
    import sys

    extractor = MelSpectrogramExtractor()
    print("Mel Spectrogram Extractor Config:")
    for k, v in extractor.config.items():
        print(f"  {k}: {v}")

    if len(sys.argv) > 1:
        filepath = sys.argv[1]
        print(f"\nProcessing: {filepath}")

        mel = extractor.extract_from_file(filepath)
        print(f"Mel shape: {mel.shape}")
        print(f"Mel range: [{mel.min():.2f}, {mel.max():.2f}]")

        # Test soft label creation
        test_landmarks = [(0.1, 1), (0.2, 3), (0.25, 4), (0.4, 1)]
        soft_labels = create_soft_labels(test_landmarks, mel.shape[0])
        print(f"\nSoft labels shape: {soft_labels.shape}")
        print(f"Label sums (should be ~1): {soft_labels.sum(dim=1)[:5]}")
