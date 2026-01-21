"""
Audio augmentation for acoustic landmark detection.

Implements various augmentation techniques for training robustness.
"""

import torch
import torchaudio
import torchaudio.transforms as T
import torchaudio.functional as F
import numpy as np
from typing import Tuple, Optional, List
import random


class AudioAugmenter:
    """
    Audio augmentation pipeline for landmark detection.

    Applies various augmentations and returns the time scaling factor
    for adjusting landmark timestamps.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        aug_prob: float = 0.8,
        time_stretch_range: Tuple[float, float] = (0.9, 1.1),
        pitch_shift_range: Tuple[int, int] = (-2, 2),
        noise_snr_range: Tuple[float, float] = (20, 40),
        gain_range: Tuple[float, float] = (-6, 6),
        enable_time_stretch: bool = True,
        enable_pitch_shift: bool = True,
        enable_noise: bool = True,
        enable_gain: bool = True,
        enable_spec_augment: bool = True
    ):
        """
        Initialize augmenter.

        Args:
            sample_rate: Audio sample rate
            aug_prob: Probability of applying any augmentation
            time_stretch_range: Range for time stretching (rate)
            pitch_shift_range: Range for pitch shift (semitones)
            noise_snr_range: Range for SNR when adding noise (dB)
            gain_range: Range for gain adjustment (dB)
            enable_*: Whether to enable specific augmentations
        """
        self.sample_rate = sample_rate
        self.aug_prob = aug_prob
        self.time_stretch_range = time_stretch_range
        self.pitch_shift_range = pitch_shift_range
        self.noise_snr_range = noise_snr_range
        self.gain_range = gain_range

        self.enable_time_stretch = enable_time_stretch
        self.enable_pitch_shift = enable_pitch_shift
        self.enable_noise = enable_noise
        self.enable_gain = enable_gain
        self.enable_spec_augment = enable_spec_augment

    def __call__(self, waveform: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """
        Apply augmentations to waveform.

        Args:
            waveform: Audio tensor of shape (1, time) or (time,)

        Returns:
            Tuple of (augmented_waveform, time_scale)
            time_scale: Factor to multiply landmark times by
        """
        if random.random() > self.aug_prob:
            return waveform, 1.0

        # Ensure 2D
        squeeze_output = False
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
            squeeze_output = True

        time_scale = 1.0

        # Time stretch (affects landmark timing)
        if self.enable_time_stretch and random.random() < 0.5:
            waveform, time_scale = self._time_stretch(waveform)

        # Pitch shift (doesn't affect timing)
        if self.enable_pitch_shift and random.random() < 0.5:
            waveform = self._pitch_shift(waveform)

        # Add noise
        if self.enable_noise and random.random() < 0.5:
            waveform = self._add_noise(waveform)

        # Gain adjustment
        if self.enable_gain and random.random() < 0.5:
            waveform = self._adjust_gain(waveform)

        if squeeze_output:
            waveform = waveform.squeeze(0)

        return waveform, time_scale

    def _time_stretch(self, waveform: torch.Tensor) -> Tuple[torch.Tensor, float]:
        """Apply time stretching."""
        rate = random.uniform(*self.time_stretch_range)

        # Use torchaudio's time stretch
        # Note: rate > 1 speeds up (shorter), rate < 1 slows down (longer)
        try:
            stretch = T.TimeStretch(
                hop_length=256,
                n_freq=201,
                fixed_rate=rate
            )

            # Convert to spectrogram, stretch, convert back
            spec_transform = T.Spectrogram(n_fft=400, hop_length=256, power=None)
            spec = spec_transform(waveform)
            stretched_spec = stretch(spec)

            # Inverse spectrogram
            griffin_lim = T.GriffinLim(n_fft=400, hop_length=256)
            waveform = griffin_lim(stretched_spec.abs())

            # Adjust for the stretching
            time_scale = 1.0 / rate

        except Exception:
            # Fallback: simple resampling-based stretch
            orig_length = waveform.shape[-1]
            new_length = int(orig_length / rate)

            # Resample to new length then back
            waveform = torch.nn.functional.interpolate(
                waveform.unsqueeze(0),
                size=new_length,
                mode='linear',
                align_corners=False
            ).squeeze(0)

            time_scale = 1.0 / rate

        return waveform, time_scale

    def _pitch_shift(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply pitch shifting."""
        n_steps = random.randint(*self.pitch_shift_range)

        if n_steps == 0:
            return waveform

        try:
            # Use torchaudio pitch shift
            waveform = F.pitch_shift(
                waveform,
                self.sample_rate,
                n_steps
            )
        except Exception:
            # Skip if pitch shift fails
            pass

        return waveform

    def _add_noise(self, waveform: torch.Tensor) -> torch.Tensor:
        """Add Gaussian noise."""
        snr_db = random.uniform(*self.noise_snr_range)

        # Compute signal power
        signal_power = waveform.pow(2).mean()

        # Compute noise power from SNR
        snr_linear = 10 ** (snr_db / 10)
        noise_power = signal_power / snr_linear

        # Generate and add noise
        noise = torch.randn_like(waveform) * torch.sqrt(noise_power)
        waveform = waveform + noise

        return waveform

    def _adjust_gain(self, waveform: torch.Tensor) -> torch.Tensor:
        """Adjust gain (volume)."""
        gain_db = random.uniform(*self.gain_range)
        gain_linear = 10 ** (gain_db / 20)

        waveform = waveform * gain_linear

        # Clip to prevent clipping
        waveform = torch.clamp(waveform, -1.0, 1.0)

        return waveform


class SpecAugment:
    """
    SpecAugment: Frequency and time masking for spectrograms.

    Applied after mel-spectrogram extraction.
    """

    def __init__(
        self,
        freq_mask_param: int = 15,
        time_mask_param: int = 20,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
        mask_value: float = 0.0
    ):
        """
        Initialize SpecAugment.

        Args:
            freq_mask_param: Maximum width of frequency mask
            time_mask_param: Maximum width of time mask
            num_freq_masks: Number of frequency masks to apply
            num_time_masks: Number of time masks to apply
            mask_value: Value to fill masked regions
        """
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.mask_value = mask_value

        self.freq_masking = T.FrequencyMasking(freq_mask_param)
        self.time_masking = T.TimeMasking(time_mask_param)

    def __call__(self, spectrogram: torch.Tensor) -> torch.Tensor:
        """
        Apply SpecAugment to spectrogram.

        Args:
            spectrogram: Tensor of shape (time, freq) or (batch, time, freq)

        Returns:
            Augmented spectrogram
        """
        # Handle different input shapes
        if spectrogram.dim() == 2:
            # (time, freq) -> (1, freq, time) for torchaudio
            spec = spectrogram.transpose(0, 1).unsqueeze(0)
        elif spectrogram.dim() == 3:
            # (batch, time, freq) -> (batch, freq, time)
            spec = spectrogram.transpose(1, 2)
        else:
            return spectrogram

        # Apply frequency masks
        for _ in range(self.num_freq_masks):
            spec = self.freq_masking(spec)

        # Apply time masks
        for _ in range(self.num_time_masks):
            spec = self.time_masking(spec)

        # Convert back to original shape
        if spectrogram.dim() == 2:
            return spec.squeeze(0).transpose(0, 1)
        else:
            return spec.transpose(1, 2)


class MixUp:
    """
    MixUp augmentation for audio/spectrogram data.

    Mixes two samples with a random weight.
    """

    def __init__(self, alpha: float = 0.2):
        """
        Initialize MixUp.

        Args:
            alpha: Beta distribution parameter
        """
        self.alpha = alpha

    def __call__(
        self,
        x1: torch.Tensor,
        y1: torch.Tensor,
        x2: torch.Tensor,
        y2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Mix two samples.

        Args:
            x1, x2: Input tensors
            y1, y2: Label tensors

        Returns:
            Mixed (x, y) tuple
        """
        lam = np.random.beta(self.alpha, self.alpha)

        x = lam * x1 + (1 - lam) * x2
        y = lam * y1 + (1 - lam) * y2

        return x, y


def compose_augmentations(augmenters: List) -> callable:
    """
    Compose multiple augmenters into a single callable.

    Args:
        augmenters: List of augmentation callables

    Returns:
        Composed augmentation function
    """
    def composed(x):
        time_scale = 1.0
        for aug in augmenters:
            result = aug(x)
            if isinstance(result, tuple):
                x, scale = result
                time_scale *= scale
            else:
                x = result
        return x, time_scale

    return composed


if __name__ == '__main__':
    # Test augmentations
    print("Testing AudioAugmenter...")

    augmenter = AudioAugmenter(
        sample_rate=16000,
        aug_prob=1.0  # Always augment for testing
    )

    # Create dummy audio
    duration = 1.0
    sample_rate = 16000
    t = torch.linspace(0, duration, int(duration * sample_rate))
    waveform = torch.sin(2 * np.pi * 440 * t).unsqueeze(0)  # 440 Hz sine wave

    print(f"Original shape: {waveform.shape}")

    # Apply augmentation
    aug_waveform, time_scale = augmenter(waveform)
    print(f"Augmented shape: {aug_waveform.shape}")
    print(f"Time scale: {time_scale:.3f}")

    # Test SpecAugment
    print("\nTesting SpecAugment...")

    spec_aug = SpecAugment()

    # Create dummy spectrogram
    spectrogram = torch.randn(100, 80)  # (time, freq)
    print(f"Original spec shape: {spectrogram.shape}")

    aug_spec = spec_aug(spectrogram)
    print(f"Augmented spec shape: {aug_spec.shape}")
