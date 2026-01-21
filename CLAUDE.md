# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Deep learning system for acoustic landmark detection based on Stevens' distinctive features theory. Detects 8 landmark types (V, G, Sc, Sr, Fc, Fr, Nc, Nr) from speech audio using Conformer-based models.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run EDA
python scripts/eda.py

# Train with default config
python scripts/train.py

# Train with specific config
python scripts/train.py --config configs/default.yaml

# Train with experiment preset
python scripts/train.py --preset e1_mel_single

# Available presets: e1_mel_single, e2_mel_per_category, e3_wav2vec2_single, e4_hubert_single, e5_hybrid_single
```

## Architecture

### Data Pipeline
- `src/data/textgrid_parser.py` - Parses Praat TextGrid files, extracts landmarks from "predLM" or "LM" tiers
- `src/data/preprocessing.py` - Mel-spectrogram extraction with 10ms frame shift
- `src/data/dataset.py` - PyTorch Dataset with soft labels (Gaussian-weighted) and speaker-stratified splits
- `src/data/augmentation.py` - Time stretch, pitch shift, noise injection, SpecAugment

### Models
- `src/models/conformer.py` - Conformer encoder with multi-head attention + convolution
- `src/models/classifier.py` - Two architectures:
  - `LandmarkClassifier`: Single 9-class model (background + 8 landmarks)
  - `PerCategoryModels`: 5 separate models (Vowel, Glide, Stop, Fricative, Nasal)
- `src/models/feature_extractors.py` - Mel, wav2vec2, HuBERT, and hybrid feature extraction

### Training
- `src/training/trainer.py` - Training loop with mixed precision, early stopping, checkpointing
- `src/training/losses.py` - Weighted CE, Focal Loss, Dice Loss
- `src/training/metrics.py` - Frame-level and landmark-level metrics with per-class tolerance

### Evaluation
- `src/evaluation/post_processing.py` - Peak detection to extract landmarks from probability curves
- `src/evaluation/evaluator.py` - Comprehensive evaluation with per-class analysis

### Configuration
- `src/utils/config.py` - Dataclass-based config with YAML support and experiment presets
- `configs/default.yaml` - Default hyperparameters

## Dataset Structure

```
dataset/
├── wav/           # 1839 audio files (44.1kHz, 0.4-1.3s)
└── textGrid/      # Matching TextGrid annotations
```

**File naming**: `{utterance}_{speaker}_{take}.ext` (e.g., `aabaa_f1_1.wav`)
- VCV syllables: 678 files across 3 speakers (f1, m1, m2)
- Real words: 1161 files with `ww_` prefix (e.g., `ww_work.wav`)

**Landmark types**:
- V (Vowel), G (Glide)
- Sc/Sr (Stop closure/release)
- Fc/Fr (Fricative closure/release)
- Nc/Nr (Nasal closure/release)

## Key Design Decisions

1. **Soft labels**: Gaussian-weighted labels with per-class sigma (V=20ms, stops=10ms) to handle annotation variability
2. **Non-causal attention**: Full bidirectional context since complete audio is available
3. **Class weighting**: Inverse frequency weighting to handle landmark imbalance
4. **Tolerance-based evaluation**: Per-class tolerance windows for landmark detection metrics
