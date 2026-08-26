"""
PyTorch Dataset for acoustic landmark detection.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Union
import json

from .textgrid_parser import extract_landmarks, parse_filename, LANDMARK_TO_IDX, VALID_LANDMARKS
from .preprocessing import MelSpectrogramExtractor, create_soft_labels, pad_or_truncate, SIGMA_MS, SIGMA_MS_BY_IDX
from ..models.feature_extractors import create_feature_extractor


class LandmarkDataset(Dataset):
    """
    Dataset for acoustic landmark detection.

    Returns mel-spectrograms and soft/hard labels for each audio file.
    """

    def __init__(
        self,
        wav_dir: Union[str, Path],
        textgrid_dir: Union[str, Path],
        file_list: Optional[List[str]] = None,
        max_duration_sec: float = 2.0,
        use_soft_labels: bool = True,
        mel_config: Optional[dict] = None,
        augmenter=None,
        return_metadata: bool = False,
        target_landmarks: Optional[List[str]] = None,
        feature_type: str = "mel",
        spec_augment=None,
        return_landmarks: bool = False
    ):
        """
        Initialize the dataset.

        Args:
            wav_dir: Directory containing WAV files
            textgrid_dir: Directory containing TextGrid files
            file_list: Optional list of file stems to use (without extension)
            max_duration_sec: Maximum audio duration (for padding/truncation)
            use_soft_labels: Whether to use soft (Gaussian) labels
            mel_config: Configuration for mel-spectrogram extractor
            augmenter: Optional AudioAugmenter instance
            return_metadata: Whether to return metadata dict
            target_landmarks: Optional list of landmarks to include (for binary classification)
            feature_type: Type of features to extract ("mel", "wav2vec2", "hubert", "hybrid")
            spec_augment: Optional SpecAugment instance applied to mel features (train only)
            return_landmarks: Return the true landmark list as a 4th element
                (use with collate_fn_with_landmarks; for val/test landmark metrics)
        """
        self.wav_dir = Path(wav_dir)
        self.textgrid_dir = Path(textgrid_dir)
        self.max_duration_sec = max_duration_sec
        self.use_soft_labels = use_soft_labels
        self.augmenter = augmenter
        self.return_metadata = return_metadata
        self.target_landmarks = target_landmarks
        self.feature_type = feature_type
        self.spec_augment = spec_augment
        self.return_landmarks = return_landmarks

        # Initialize mel extractor (used for audio loading and mel features)
        mel_config = mel_config or {}
        self.mel_extractor = MelSpectrogramExtractor(**mel_config)

        # Initialize feature extractor based on feature_type
        if feature_type == "mel":
            self.feature_extractor = None  # Use mel_extractor.extract() directly
            self.frame_shift_ms = self.mel_extractor.frame_shift * 1000  # Convert to ms
        else:
            # Create nn.Module feature extractor for wav2vec2/hubert/hybrid
            if feature_type == "hybrid":
                self.feature_extractor = create_feature_extractor(
                    feature_type,
                    pretrained_model="wav2vec2",
                    mel_config=mel_config
                )
            else:
                self.feature_extractor = create_feature_extractor(feature_type)
            self.frame_shift_ms = self.feature_extractor.frame_shift_ms
            # Put feature extractor in eval mode
            self.feature_extractor.eval()

        # Compute max frames based on duration and frame shift
        # frame_shift_ms is in milliseconds, max_duration_sec is in seconds
        self.max_frames = int(max_duration_sec * 1000 / self.frame_shift_ms)

        # Number of classes
        if target_landmarks:
            self.num_classes = 2  # Binary: background + target
            self.landmark_to_idx = {'background': 0}
            for lm in target_landmarks:
                self.landmark_to_idx[lm] = 1  # All targets map to class 1
        else:
            self.num_classes = 9  # background + 8 landmarks
            self.landmark_to_idx = LANDMARK_TO_IDX

        # Get file list
        if file_list is not None:
            self.file_stems = file_list
        else:
            # Find all files with both wav and textgrid
            wav_stems = {f.stem for f in self.wav_dir.glob("*.wav")}
            tg_stems = {f.stem for f in self.textgrid_dir.glob("*.TextGrid")}
            self.file_stems = sorted(wav_stems & tg_stems)

        # Sigma values for soft labels come from the canonical table in preprocessing
        if target_landmarks:
            # For binary classification, use average sigma of target landmarks
            avg_sigma = np.mean([SIGMA_MS[lm] for lm in target_landmarks])
            self.sigma_ms = {1: avg_sigma}
        else:
            self.sigma_ms = dict(SIGMA_MS_BY_IDX)

    def __len__(self) -> int:
        return len(self.file_stems)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict]]:
        """
        Get a single sample.

        Returns:
            Tuple of (features, labels, metadata)
            - features: (max_frames, feature_dim) - mel, wav2vec2, hubert, or hybrid features
            - labels: (max_frames, num_classes) for soft labels or (max_frames,) for hard
            - metadata: dict with file info (if return_metadata=True)
        """
        file_stem = self.file_stems[idx]

        # Paths
        wav_path = self.wav_dir / f"{file_stem}.wav"
        tg_path = self.textgrid_dir / f"{file_stem}.TextGrid"

        # Load and process audio
        waveform, sr = self.mel_extractor.load_audio(wav_path)

        # Apply augmentation (if available and in training mode)
        # Note: augmentation is only applied for mel features currently
        aug_time_scale = 1.0
        if self.augmenter is not None and self.feature_type == "mel":
            waveform, aug_time_scale = self.augmenter(waveform)

        # Extract features based on feature_type
        if self.feature_type == "mel":
            # Use mel spectrogram extractor
            features = self.mel_extractor.extract(waveform)
            if self.spec_augment is not None:
                features = self.spec_augment(features)
            num_frames = features.shape[0]
            frame_shift_sec = self.mel_extractor.frame_shift
        else:
            # Use nn.Module feature extractor (wav2vec2, hubert, or hybrid)
            # waveform is already a tensor from load_audio, just need to ensure correct shape
            # load_audio returns (channels, samples), feature extractor expects (batch, samples)
            if waveform.dim() == 2:
                waveform_tensor = waveform.squeeze(0).unsqueeze(0)  # (1, channels, samples) -> (1, samples)
            else:
                waveform_tensor = waveform.unsqueeze(0)  # (samples,) -> (1, samples)
            with torch.no_grad():
                features = self.feature_extractor(waveform_tensor)
            features = features.squeeze(0)  # Remove batch dimension
            num_frames = features.shape[0]
            frame_shift_sec = self.frame_shift_ms / 1000.0  # Convert ms to sec

        # Extract landmarks
        landmarks_raw = extract_landmarks(str(tg_path), valid_only=True)

        # Convert landmarks to (time, class_idx) format
        landmarks = []
        for lm in landmarks_raw:
            # Filter by target_landmarks if specified
            if self.target_landmarks and lm.label not in self.target_landmarks:
                continue
            time = lm.time * aug_time_scale  # Scale time if augmented
            class_idx = self.landmark_to_idx.get(lm.label, 0)
            if class_idx > 0:
                landmarks.append((time, class_idx))

        # Create labels
        if self.use_soft_labels:
            labels = create_soft_labels(
                landmarks,
                num_frames=num_frames,
                frame_shift_sec=frame_shift_sec,
                num_classes=self.num_classes,
                sigma_ms=self.sigma_ms
            )
        else:
            labels = torch.zeros(num_frames, dtype=torch.long)
            for time, class_idx in landmarks:
                frame_idx = int(time / frame_shift_sec)
                if 0 <= frame_idx < num_frames:
                    labels[frame_idx] = class_idx

        # Pad or truncate to max_frames
        features = pad_or_truncate(features, self.max_frames, pad_value=0.0)

        if self.use_soft_labels:
            # For soft labels, pad with background
            if labels.shape[0] < self.max_frames:
                pad_size = self.max_frames - labels.shape[0]
                padding = torch.zeros(pad_size, self.num_classes)
                padding[:, 0] = 1.0  # All background
                labels = torch.cat([labels, padding], dim=0)
            else:
                labels = labels[:self.max_frames]
        else:
            labels = pad_or_truncate(labels.unsqueeze(-1), self.max_frames, pad_value=0).squeeze(-1)

        # Create attention mask (1 for real frames, 0 for padding)
        attention_mask = torch.zeros(self.max_frames)
        attention_mask[:min(num_frames, self.max_frames)] = 1.0

        if self.return_metadata:
            metadata = {
                'file_stem': file_stem,
                'num_frames': num_frames,
                'num_landmarks': len(landmarks),
                'landmarks': landmarks,
                'attention_mask': attention_mask,
                **parse_filename(file_stem)
            }
            return features, labels, metadata
        elif self.return_landmarks:
            return features, labels, attention_mask, landmarks
        else:
            return features, labels, attention_mask

    def get_landmark_counts(self) -> Dict[str, int]:
        """Count landmarks across the dataset."""
        counts = {lm: 0 for lm in VALID_LANDMARKS}

        for file_stem in self.file_stems:
            tg_path = self.textgrid_dir / f"{file_stem}.TextGrid"
            landmarks = extract_landmarks(str(tg_path), valid_only=True)
            for lm in landmarks:
                counts[lm.label] += 1

        return counts


def create_train_test_split(
    wav_dir: Union[str, Path],
    textgrid_dir: Union[str, Path],
    test_ratio: float = 0.1,
    seed: int = 42,
    stratify_by_speaker: bool = True
) -> Tuple[List[str], List[str]]:
    """
    Create train/test split with speaker stratification.

    Args:
        wav_dir: Directory containing WAV files
        textgrid_dir: Directory containing TextGrid files
        test_ratio: Fraction of data for test set
        seed: Random seed for reproducibility
        stratify_by_speaker: Whether to stratify by speaker

    Returns:
        Tuple of (train_stems, test_stems)
    """
    wav_dir = Path(wav_dir)
    textgrid_dir = Path(textgrid_dir)

    # Get all valid file stems
    wav_stems = {f.stem for f in wav_dir.glob("*.wav")}
    tg_stems = {f.stem for f in textgrid_dir.glob("*.TextGrid")}
    all_stems = sorted(wav_stems & tg_stems)

    np.random.seed(seed)

    if stratify_by_speaker:
        # Group files by speaker/type
        groups = {
            'f1': [], 'm1': [], 'm2': [], 'ww': []
        }

        for stem in all_stems:
            info = parse_filename(stem)
            if info['is_real_word']:
                groups['ww'].append(stem)
            elif info['speaker'] in groups:
                groups[info['speaker']].append(stem)
            else:
                groups['ww'].append(stem)  # Default

        # Split each group
        train_stems = []
        test_stems = []

        for group_stems in groups.values():
            if not group_stems:
                continue

            np.random.shuffle(group_stems)
            split_idx = int(len(group_stems) * (1 - test_ratio))

            train_stems.extend(group_stems[:split_idx])
            test_stems.extend(group_stems[split_idx:])
    else:
        # Simple random split
        np.random.shuffle(all_stems)
        split_idx = int(len(all_stems) * (1 - test_ratio))

        train_stems = all_stems[:split_idx]
        test_stems = all_stems[split_idx:]

    return train_stems, test_stems


def create_train_val_test_split(
    wav_dir: Union[str, Path],
    textgrid_dir: Union[str, Path],
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    stratify_by_speaker: bool = True
) -> Tuple[List[str], List[str], List[str]]:
    """
    Create train/val/test split with speaker stratification.

    Validation is held out for model selection / early stopping; the test set
    stays untouched until final evaluation.

    Returns:
        Tuple of (train_stems, val_stems, test_stems)
    """
    wav_dir = Path(wav_dir)
    textgrid_dir = Path(textgrid_dir)

    wav_stems = {f.stem for f in wav_dir.glob("*.wav")}
    tg_stems = {f.stem for f in textgrid_dir.glob("*.TextGrid")}
    all_stems = sorted(wav_stems & tg_stems)

    rng = np.random.RandomState(seed)

    if stratify_by_speaker:
        groups = {'f1': [], 'm1': [], 'm2': [], 'ww': []}
        for stem in all_stems:
            info = parse_filename(stem)
            if info['is_real_word']:
                groups['ww'].append(stem)
            elif info['speaker'] in groups:
                groups[info['speaker']].append(stem)
            else:
                groups['ww'].append(stem)
        group_lists = [g for g in groups.values() if g]
    else:
        group_lists = [list(all_stems)]

    train_stems, val_stems, test_stems = [], [], []
    for group_stems in group_lists:
        rng.shuffle(group_stems)
        n = len(group_stems)
        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))
        test_stems.extend(group_stems[:n_test])
        val_stems.extend(group_stems[n_test:n_test + n_val])
        train_stems.extend(group_stems[n_test + n_val:])

    return sorted(train_stems), sorted(val_stems), sorted(test_stems)


def create_kfold_splits(
    wav_dir: Union[str, Path],
    textgrid_dir: Union[str, Path],
    n_folds: int = 5,
    seed: int = 42
) -> List[Tuple[List[str], List[str]]]:
    """
    Create K-fold cross-validation splits.

    Args:
        wav_dir: Directory containing WAV files
        textgrid_dir: Directory containing TextGrid files
        n_folds: Number of folds
        seed: Random seed

    Returns:
        List of (train_stems, val_stems) tuples for each fold
    """
    wav_dir = Path(wav_dir)
    textgrid_dir = Path(textgrid_dir)

    # Get all valid file stems
    wav_stems = {f.stem for f in wav_dir.glob("*.wav")}
    tg_stems = {f.stem for f in textgrid_dir.glob("*.TextGrid")}
    all_stems = sorted(wav_stems & tg_stems)

    np.random.seed(seed)
    np.random.shuffle(all_stems)

    # Create folds
    fold_size = len(all_stems) // n_folds
    folds = []

    for i in range(n_folds):
        start_idx = i * fold_size
        if i == n_folds - 1:
            end_idx = len(all_stems)
        else:
            end_idx = start_idx + fold_size

        val_stems = all_stems[start_idx:end_idx]
        train_stems = all_stems[:start_idx] + all_stems[end_idx:]

        folds.append((train_stems, val_stems))

    return folds


def save_split(
    train_stems: List[str],
    test_stems: List[str],
    filepath: Union[str, Path],
    val_stems: Optional[List[str]] = None
):
    """Save train[/val]/test split to JSON file."""
    data = {
        'train': train_stems,
        'test': test_stems,
        'train_size': len(train_stems),
        'test_size': len(test_stems)
    }
    if val_stems is not None:
        data['val'] = val_stems
        data['val_size'] = len(val_stems)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_split(filepath: Union[str, Path]) -> Tuple[List[str], List[str]]:
    """Load train/test split from JSON file (backward-compatible 2-way view)."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data['train'], data['test']


def load_split3(filepath: Union[str, Path]) -> Tuple[List[str], List[str], List[str]]:
    """Load train/val/test split from JSON file ('val' empty if absent)."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data['train'], data.get('val', []), data['test']


def collate_fn(batch):
    """
    Custom collate function for DataLoader.

    Handles variable length sequences by padding.
    """
    mels = torch.stack([item[0] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    masks = torch.stack([item[2] for item in batch])

    return mels, labels, masks


def collate_fn_with_landmarks(batch):
    """
    Collate for datasets constructed with return_landmarks=True.

    Returns (features, labels, masks, landmarks) where landmarks is a list
    (per sample) of (time_sec, class_idx) tuples — the true annotation times,
    used for landmark-level validation metrics.
    """
    mels = torch.stack([item[0] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    masks = torch.stack([item[2] for item in batch])
    landmarks = [item[3] for item in batch]

    return mels, labels, masks, landmarks


if __name__ == '__main__':
    # Test the dataset
    import sys

    project_root = Path(__file__).parent.parent.parent
    wav_dir = project_root / 'dataset' / 'wav'
    tg_dir = project_root / 'dataset' / 'textGrid'

    print("Testing LandmarkDataset...")
    print(f"WAV dir: {wav_dir}")
    print(f"TextGrid dir: {tg_dir}")

    # Create dataset
    dataset = LandmarkDataset(
        wav_dir=wav_dir,
        textgrid_dir=tg_dir,
        max_duration_sec=2.0,
        use_soft_labels=True,
        return_metadata=True
    )

    print(f"\nDataset size: {len(dataset)}")

    # Get a sample
    mel, labels, metadata = dataset[0]
    print(f"\nSample 0:")
    print(f"  File: {metadata['file_stem']}")
    print(f"  Mel shape: {mel.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Num landmarks: {metadata['num_landmarks']}")
    print(f"  Landmarks: {metadata['landmarks']}")

    # Test train/test split
    print("\nTesting train/test split...")
    train_stems, test_stems = create_train_test_split(wav_dir, tg_dir)
    print(f"Train size: {len(train_stems)}")
    print(f"Test size: {len(test_stems)}")

    # Get landmark counts
    print("\nLandmark counts:")
    counts = dataset.get_landmark_counts()
    for lm, count in sorted(counts.items()):
        print(f"  {lm}: {count}")
