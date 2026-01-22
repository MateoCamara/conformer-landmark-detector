"""
Hugging Face dataset loader for Pink Trombone synthetic landmark data.

Dataset: mcamara/all-words-in-english-with-pink-trombone
- 115,487 synthesized English words
- 48kHz audio (resampled to 16kHz for training)
- JSON landmarks with type, time, name
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import ast
import hashlib
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import torchaudio
import torchaudio.transforms as T

from .textgrid_parser import LANDMARK_TO_IDX, VALID_LANDMARKS
from .preprocessing import MelSpectrogramExtractor


class PinkTromboneDataset(Dataset):
    """
    PyTorch Dataset for Pink Trombone synthetic landmark data from Hugging Face.
    """

    def __init__(
        self,
        split: str = 'train',
        target_sample_rate: int = 16000,
        max_duration_sec: float = 3.0,
        use_soft_labels: bool = True,
        mel_config: Optional[Dict] = None,
        augmenter: Optional[Any] = None,
        cache_dir: Optional[str] = None,
        target_landmarks: Optional[List[str]] = None,
        return_metadata: bool = False
    ):
        """
        Initialize the Pink Trombone dataset.

        Args:
            split: 'train', 'val', or 'test' (90/5/5 split by word hash)
            target_sample_rate: Target sample rate (default 16kHz)
            max_duration_sec: Maximum audio duration in seconds
            use_soft_labels: Use Gaussian soft labels
            mel_config: Mel-spectrogram configuration
            augmenter: Optional audio augmenter
            cache_dir: Cache directory for HF datasets
            target_landmarks: List of landmarks to include (None = all)
            return_metadata: Return metadata dict
        """
        super().__init__()

        self.target_sample_rate = target_sample_rate
        self.max_duration_sec = max_duration_sec
        self.use_soft_labels = use_soft_labels
        self.augmenter = augmenter
        self.target_landmarks = target_landmarks
        self.return_metadata = return_metadata

        # Mel config
        self.mel_config = mel_config or {
            'sample_rate': target_sample_rate,
            'n_mels': 80,
            'n_fft': 400,
            'hop_length': 160,
            'f_min': 0.0,
            'f_max': 8000.0,
            'normalize': True
        }

        # Frame parameters
        self.hop_length = self.mel_config['hop_length']
        self.frame_shift_sec = self.hop_length / self.target_sample_rate

        # Soft label parameters (per-class sigma in seconds)
        self.label_sigma = {
            'V': 0.020, 'G': 0.015,
            'Sc': 0.010, 'Sr': 0.010,
            'Fc': 0.012, 'Fr': 0.012,
            'Nc': 0.010, 'Nr': 0.010
        }

        # Number of classes
        if target_landmarks:
            self.num_classes = 2  # Binary: background + target
            self.landmark_to_idx = {'background': 0}
            for i, lm in enumerate(target_landmarks):
                self.landmark_to_idx[lm] = 1  # All targets map to class 1
        else:
            self.num_classes = 9
            self.landmark_to_idx = LANDMARK_TO_IDX

        # Load dataset from Hugging Face
        print(f"Loading Pink Trombone dataset from Hugging Face...")
        self._load_dataset(split, cache_dir)
        print(f"Loaded {len(self.indices)} samples for {split} split")

        # Resampler
        self.resampler = None  # Will be created on first use

    def _load_dataset(self, split: str, cache_dir: Optional[str]):
        """Load dataset from Hugging Face and create split indices."""
        from datasets import load_dataset, Audio

        # Load full dataset with audio decoding disabled
        self.hf_dataset = load_dataset(
            "mcamara/all-words-in-english-with-pink-trombone",
            split="train",
            cache_dir=cache_dir
        )

        # Cast audio column to decode=False to avoid automatic decoding
        # We'll decode with soundfile/torchaudio ourselves
        self.hf_dataset = self.hf_dataset.cast_column("audio", Audio(decode=False))

        # Create deterministic split based on word hash
        # Use the 'id' column directly without decoding audio
        self.indices = []
        for i in range(len(self.hf_dataset)):
            word = self.hf_dataset[i]['id']
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % 1000

            if split == 'train' and bucket < 900:
                self.indices.append(i)
            elif split == 'val' and 900 <= bucket < 950:
                self.indices.append(i)
            elif split == 'test' and bucket >= 950:
                self.indices.append(i)
            elif split == 'all':
                self.indices.append(i)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        """Get a single sample."""
        real_idx = self.indices[idx]
        example = self.hf_dataset[real_idx]

        # Get audio - decode manually from bytes using ffmpeg
        audio_dict = example['audio']
        audio_bytes = audio_dict['bytes']

        waveform, source_sr = self._decode_audio(audio_bytes)

        # Ensure 1D array
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)

        # Resample to target sample rate
        if source_sr != self.target_sample_rate:
            waveform = self._resample(waveform, source_sr, self.target_sample_rate)

        # Truncate if too long
        max_samples = int(self.max_duration_sec * self.target_sample_rate)
        if len(waveform) > max_samples:
            waveform = waveform[:max_samples]

        # Parse landmarks (stored as Python literal, not JSON)
        landmarks = ast.literal_eval(example['landmarks'])
        landmark_list = [(lm['time'], lm['type']) for lm in landmarks
                        if lm['type'] in VALID_LANDMARKS]

        # Filter landmarks if target_landmarks specified
        if self.target_landmarks:
            landmark_list = [(t, lm) for t, lm in landmark_list
                            if lm in self.target_landmarks]

        # Apply augmentation (adjusts landmark times for time stretch)
        if self.augmenter is not None:
            waveform, landmark_list = self.augmenter(waveform, landmark_list)

        # Compute mel spectrogram
        if not hasattr(self, '_mel_extractor'):
            self._mel_extractor = MelSpectrogramExtractor(
                sample_rate=self.target_sample_rate,
                n_mels=self.mel_config.get('n_mels', 80),
                n_fft=self.mel_config.get('n_fft', 400),
                hop_length=self.mel_config.get('hop_length', 160),
                f_min=self.mel_config.get('f_min', 0.0),
                f_max=self.mel_config.get('f_max', 8000.0),
                normalize=self.mel_config.get('normalize', True)
            )
        waveform_tensor = torch.tensor(waveform)
        mel = self._mel_extractor.extract(waveform_tensor).numpy()

        num_frames = mel.shape[0]

        # Create labels
        if self.use_soft_labels:
            labels = self._create_soft_labels(landmark_list, num_frames)
        else:
            labels = self._create_hard_labels(landmark_list, num_frames)

        # Convert to tensors
        mel_tensor = torch.tensor(mel, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.float32 if self.use_soft_labels else torch.long)

        if self.return_metadata:
            metadata = {
                'word': example['id'],
                'landmarks': landmark_list,
                'num_frames': num_frames,
                'duration_sec': len(waveform) / self.target_sample_rate
            }
            return mel_tensor, labels_tensor, metadata

        return mel_tensor, labels_tensor

    def _decode_audio(self, audio_bytes: bytes) -> Tuple[np.ndarray, int]:
        """Decode audio bytes using ffmpeg (from imageio-ffmpeg)."""
        import tempfile
        import subprocess
        import soundfile as sf
        import imageio_ffmpeg as ffmpeg
        import os

        ffmpeg_path = ffmpeg.get_ffmpeg_exe()

        # Write bytes to temp file
        with tempfile.NamedTemporaryFile(suffix='.webm', delete=False) as f:
            f.write(audio_bytes)
            temp_input = f.name

        temp_output = temp_input + '.wav'

        try:
            # Decode with ffmpeg to WAV
            cmd = [
                ffmpeg_path, '-i', temp_input,
                '-f', 'wav', '-acodec', 'pcm_f32le',
                '-ac', '1',  # mono
                '-loglevel', 'error',
                temp_output, '-y'
            ]
            subprocess.run(cmd, capture_output=True, check=True)

            # Load the decoded WAV
            waveform, sr = sf.read(temp_output, dtype='float32')

        finally:
            # Cleanup temp files
            if os.path.exists(temp_input):
                os.unlink(temp_input)
            if os.path.exists(temp_output):
                os.unlink(temp_output)

        return waveform, sr

    def _resample(self, waveform: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
        """Resample audio to target sample rate."""
        if self.resampler is None or self._current_source_sr != source_sr:
            self.resampler = T.Resample(source_sr, target_sr)
            self._current_source_sr = source_sr

        waveform_tensor = torch.tensor(waveform).unsqueeze(0)
        resampled = self.resampler(waveform_tensor).squeeze(0).numpy()
        return resampled

    def _create_soft_labels(
        self,
        landmarks: List[Tuple[float, str]],
        num_frames: int
    ) -> np.ndarray:
        """Create soft labels with Gaussian weighting."""
        labels = np.zeros((num_frames, self.num_classes), dtype=np.float32)
        labels[:, 0] = 1.0  # Background

        frame_times = np.arange(num_frames) * self.frame_shift_sec

        for time_sec, lm_type in landmarks:
            if lm_type not in self.landmark_to_idx:
                continue

            class_idx = self.landmark_to_idx[lm_type]
            sigma = self.label_sigma.get(lm_type, 0.015)

            # Gaussian weights
            distances = np.abs(frame_times - time_sec)
            weights = np.exp(-0.5 * (distances / sigma) ** 2)

            # Apply weights
            labels[:, class_idx] = np.maximum(labels[:, class_idx], weights)
            labels[:, 0] = np.minimum(labels[:, 0], 1.0 - weights)

        # Normalize
        labels = labels / (labels.sum(axis=1, keepdims=True) + 1e-8)

        return labels

    def _create_hard_labels(
        self,
        landmarks: List[Tuple[float, str]],
        num_frames: int
    ) -> np.ndarray:
        """Create hard labels (one-hot)."""
        labels = np.zeros(num_frames, dtype=np.int64)

        frame_times = np.arange(num_frames) * self.frame_shift_sec

        for time_sec, lm_type in landmarks:
            if lm_type not in self.landmark_to_idx:
                continue

            class_idx = self.landmark_to_idx[lm_type]
            tolerance = self.label_sigma.get(lm_type, 0.015)

            # Find frames within tolerance
            mask = np.abs(frame_times - time_sec) <= tolerance
            labels[mask] = class_idx

        return labels

    def get_landmark_counts(self) -> Dict[str, int]:
        """Count landmarks in the dataset (samples a subset for efficiency)."""
        counts = {lm: 0 for lm in VALID_LANDMARKS}
        counts['background'] = 0

        # Sample up to 10000 examples for efficiency
        sample_size = min(10000, len(self))
        sample_indices = np.random.choice(len(self), sample_size, replace=False)

        for idx in sample_indices:
            real_idx = self.indices[idx]
            example = self.hf_dataset[real_idx]
            landmarks = ast.literal_eval(example['landmarks'])

            for lm in landmarks:
                if lm['type'] in counts:
                    counts[lm['type']] += 1

        # Estimate background frames
        counts['background'] = sample_size * 100  # Rough estimate

        return counts


def collate_fn_hf(batch):
    """Collate function for variable length sequences."""
    if len(batch[0]) == 3:  # With metadata
        mels, labels, metadata = zip(*batch)
    else:
        mels, labels = zip(*batch)
        metadata = None

    # Find max length
    max_len = max(m.shape[0] for m in mels)

    # Pad sequences
    batch_size = len(mels)
    feature_dim = mels[0].shape[1]

    if labels[0].dim() == 1:
        # Hard labels
        padded_mels = torch.zeros(batch_size, max_len, feature_dim)
        padded_labels = torch.zeros(batch_size, max_len, dtype=torch.long)
    else:
        # Soft labels
        num_classes = labels[0].shape[1]
        padded_mels = torch.zeros(batch_size, max_len, feature_dim)
        padded_labels = torch.zeros(batch_size, max_len, num_classes)

    masks = torch.zeros(batch_size, max_len)

    for i, (mel, label) in enumerate(zip(mels, labels)):
        length = mel.shape[0]
        padded_mels[i, :length] = mel
        padded_labels[i, :length] = label
        masks[i, :length] = 1

    if metadata is not None:
        return padded_mels, padded_labels, masks, metadata

    return padded_mels, padded_labels, masks


def create_hf_dataloaders(
    batch_size: int = 32,
    num_workers: int = 4,
    max_duration_sec: float = 3.0,
    use_soft_labels: bool = True,
    mel_config: Optional[Dict] = None,
    augmenter: Optional[Any] = None,
    cache_dir: Optional[str] = None
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train/val/test dataloaders for Pink Trombone dataset.
    """
    train_dataset = PinkTromboneDataset(
        split='train',
        max_duration_sec=max_duration_sec,
        use_soft_labels=use_soft_labels,
        mel_config=mel_config,
        augmenter=augmenter,
        cache_dir=cache_dir
    )

    val_dataset = PinkTromboneDataset(
        split='val',
        max_duration_sec=max_duration_sec,
        use_soft_labels=use_soft_labels,
        mel_config=mel_config,
        augmenter=None,  # No augmentation for validation
        cache_dir=cache_dir
    )

    test_dataset = PinkTromboneDataset(
        split='test',
        max_duration_sec=max_duration_sec,
        use_soft_labels=use_soft_labels,
        mel_config=mel_config,
        augmenter=None,
        cache_dir=cache_dir
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn_hf,
        pin_memory=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn_hf,
        pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn_hf,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Test the dataset
    print("Testing PinkTromboneDataset...")

    dataset = PinkTromboneDataset(split='train', return_metadata=True)
    print(f"Train split size: {len(dataset)}")

    # Get a sample
    mel, labels, metadata = dataset[0]
    print(f"\nSample:")
    print(f"  Word: {metadata['word']}")
    print(f"  Mel shape: {mel.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Duration: {metadata['duration_sec']:.2f}s")
    print(f"  Landmarks: {metadata['landmarks']}")

    # Test dataloader
    print("\nTesting dataloader...")
    train_loader, val_loader, test_loader = create_hf_dataloaders(batch_size=4, num_workers=0)
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")

    batch = next(iter(train_loader))
    print(f"\nBatch shapes:")
    print(f"  Mels: {batch[0].shape}")
    print(f"  Labels: {batch[1].shape}")
    print(f"  Masks: {batch[2].shape}")
