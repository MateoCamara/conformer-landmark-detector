# Acoustic Landmark Detection System

A deep learning system for detecting acoustic landmarks in speech audio, based on Kenneth Stevens' theory of distinctive features in phonetics.

## Overview

This project implements an automatic acoustic landmark detector that identifies key acoustic events in speech signals. Acoustic landmarks are points in speech where there are abrupt changes in the acoustic signal, corresponding to articulatory events.

### Landmark Types

The system detects 8 types of acoustic landmarks:

| Landmark | Description | Example |
|----------|-------------|---------|
| **V** | Vowel - peak of vowel/sonorant | Center of vowel sound |
| **G** | Glide - transition between vowel and consonant | /w/, /y/ sounds |
| **Sc** | Stop closure - onset of stop consonant closure | Beginning of /p/, /t/, /k/, /b/, /d/, /g/ |
| **Sr** | Stop release - release burst of stop consonant | Release of /p/, /t/, /k/, /b/, /d/, /g/ |
| **Fc** | Fricative closure - onset of frication | Beginning of /f/, /s/, /sh/ |
| **Fr** | Fricative release - end of frication | End of /f/, /s/, /sh/ |
| **Nc** | Nasal closure - onset of nasal murmur | Beginning of /m/, /n/, /ng/ |
| **Nr** | Nasal release - end of nasal murmur | End of /m/, /n/, /ng/ |

## Neural Network Architecture

### Conformer Encoder

The model uses a **Conformer** (Convolution-augmented Transformer) architecture, which combines the strengths of:
- **Transformers**: Capture long-range dependencies through self-attention
- **CNNs**: Model local acoustic patterns through convolution

```
Input (Mel-spectrogram)
        |
        v
  Linear Projection (80 -> 256)
        |
        v
  +-----------------+
  | Conformer Block | x12
  |  - Feed Forward |
  |  - Multi-Head   |
  |    Attention    |
  |  - Convolution  |
  |  - Feed Forward |
  +-----------------+
        |
        v
  Classification Head
  (256 -> 9 classes)
        |
        v
  Output (per-frame probabilities)
```

### Model Specifications

| Parameter | Value |
|-----------|-------|
| Input dimension | 80 (mel-spectrogram bins) |
| Model dimension (d_model) | 256 |
| Number of layers | 12 |
| Attention heads | 4 |
| Feed-forward dimension | 1024 |
| Convolution kernel size | 31 |
| Dropout | 0.1 |
| Classifier dropout | 0.3 |
| Total parameters | ~15M |

### Why Conformer?

1. **Local + Global Context**: Convolution captures local acoustic patterns (formant transitions, bursts) while attention captures long-range dependencies (coarticulation effects)
2. **Position-aware**: Relative positional encoding helps the model understand temporal structure
3. **State-of-the-art in Speech**: Conformer has achieved excellent results in speech recognition and related tasks

## Training Process

### Data Pipeline

1. **Audio Loading**: WAV files resampled to 16kHz
2. **Feature Extraction**: 80-dimensional mel-spectrograms
   - Window: 25ms (400 samples)
   - Hop: 10ms (160 samples)
   - Frequency range: 0-8000 Hz
3. **Label Generation**: Soft labels using Gaussian weighting around landmark times

### Soft Labels

Instead of hard (one-hot) labels, we use soft labels with Gaussian weighting to account for annotation uncertainty:

```
Label probability = exp(-distance^2 / (2 * sigma^2))
```

Different sigma values per landmark type:
- V: 20ms (vowels have more timing variability)
- G: 15ms
- Sc/Sr: 10ms (stops have precise acoustic boundaries)
- Fc/Fr: 12ms
- Nc/Nr: 10ms

### Data Augmentation

To prevent overfitting and improve generalization:

| Augmentation | Range |
|--------------|-------|
| Time stretch | 0.9x - 1.1x |
| Pitch shift | -2 to +2 semitones |
| Gaussian noise | SNR 20-40 dB |
| Gain variation | -6 to +6 dB |
| SpecAugment | Frequency/time masking |

### Loss Function

**Weighted Cross-Entropy Loss** with:
- Class weights inversely proportional to frequency (handles class imbalance)
- Label smoothing (0.1) to prevent overconfident predictions

### Optimization

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 0.01 |
| Scheduler | Cosine Annealing with Warm Restarts |
| Batch size | 32 |
| Epochs | 100 (early stopping) |
| Gradient clipping | 1.0 |
| Mixed precision (AMP) | Enabled |

### Training Details

- **Dataset**: 1,839 audio files (678 VCV syllables + 1,161 real words)
- **Split**: 90% train / 10% test (stratified by speaker)
- **Training time**: ~13 hours on GPU
- **Best model**: Epoch 63 (early stopped at epoch 78)

## Results

### Performance Summary (20ms tolerance, with optimized per-class thresholds)

| Landmark | Precision | Recall | F1 Score | Threshold |
|----------|-----------|--------|----------|-----------|
| V | 0.525 | 0.525 | 0.525 | 0.35 |
| G | 0.622 | 0.615 | 0.619 | 0.35 |
| **Sc** | 0.824 | 0.899 | **0.860** | 0.30 |
| **Sr** | 0.859 | 0.921 | **0.889** | 0.30 |
| Fc | 0.806 | 0.651 | 0.720 | 0.75 |
| **Fr** | 0.835 | 0.786 | **0.810** | 0.45 |
| Nc | 0.714 | 0.854 | 0.778 | 0.90 |
| Nr | 0.564 | 0.564 | 0.564 | 0.85 |
| **Overall** | 0.701 | 0.706 | **0.704** | - |

### Per-Class Threshold Optimization

Instead of using a single global threshold for all landmark classes, we optimize the detection threshold independently for each class by maximizing F1 score at 20ms tolerance. This yields a **+2.3% improvement** over the global optimal threshold (0.50).

**Key insight**: Different landmarks require different thresholds:
- **Stops (Sc, Sr)**: Low threshold (0.30) - model is very confident about these
- **Fricatives (Fc)**: High threshold (0.75) - need to be selective to avoid false positives
- **Nasals (Nc, Nr)**: Very high threshold (0.85-0.90) - model produces many false positives otherwise
- **Vowels/Glides (V, G)**: Medium-low (0.35) - balance precision and recall

### ROC-AUC Scores

All landmark classes show excellent frame-level discrimination:
- V: 0.944 | G: 0.993 | Sc: 0.988 | Sr: 0.986
- Fc: 0.927 | Fr: 0.939 | Nc: 0.999 | Nr: 0.994

### Key Observations

1. **Stop consonants (Sc, Sr) perform best** - Clear acoustic boundaries make detection easier
2. **Fricative release (Fr) is well-detected** - Distinct spectral characteristics
3. **Vowels (V) have lower precision** - More timing variability in annotations
4. **Per-class thresholds significantly improve Fc performance** - From 0.64 to 0.72 F1

## Usage

### Training

```bash
# Default configuration
python scripts/train.py

# Custom config
python scripts/train.py --config configs/custom.yaml

# Use experiment preset
python scripts/train.py --preset e1_mel_single
```

### Evaluation

```bash
python scripts/evaluate_model.py --checkpoint outputs/landmark_detector/best_model.pt
```

### Inference

Detect landmarks in a single audio file and write them to JSON:

```bash
python scripts/predict.py \
    --audio path/to/audio.wav \
    --checkpoint outputs/landmark_detector/best_model.pt \
    --output predictions.json
```

The output JSON contains a `landmarks` list of `{type, time_ms, confidence}`
entries, using the per-class detection thresholds tuned at 20 ms tolerance.

> **Note:** `--preset` names (e.g. `e1_mel_single`, defined in `src/utils/config.py`)
> are distinct from the experiment names used by `scripts/run_experiments.py`
> (e.g. `E1_single_multiclass`). Use the preset names with `scripts/train.py --preset`.

## Project Structure

```
landmark-detector/
├── dataset/
│   ├── wav/              # Audio files
│   └── textGrid/         # Praat TextGrid annotations
├── src/
│   ├── data/             # Data loading and preprocessing
│   ├── models/           # Conformer model architecture
│   ├── training/         # Training loop and losses
│   └── evaluation/       # Metrics and post-processing
├── scripts/
│   ├── eda.py            # Exploratory data analysis
│   ├── train.py          # Training script
│   └── evaluate_model.py # Comprehensive evaluation
├── configs/
│   └── default.yaml      # Default hyperparameters
└── outputs/
    ├── landmark_detector/  # Saved models
    └── evaluation/         # Evaluation plots
```

## Requirements

Python 3.9+ and PyTorch. Install everything with:

```bash
pip install -r requirements.txt
```

Key dependencies: `torch`, `torchaudio`, `transformers`, `datasets`, `librosa`,
`numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `pyyaml`, `tqdm`.
`wandb` is optional (enable logging with `--wandb`).

## References

- Stevens, K. N. (2002). Toward a model for lexical access based on acoustic landmarks and distinctive features. *Journal of the Acoustical Society of America*, 111(4), 1872-1891.
- Gulati, A., et al. (2020). Conformer: Convolution-augmented Transformer for Speech Recognition. *Interspeech 2020*.

## Citation

If you use this code, please cite the accompanying paper:

```bibtex
@inproceedings{camara2026conformer-landmarks,
  title={Conformer-based Acoustic Landmark Detection},
  author={C\'amara, Mateo},
  booktitle={Interspeech},
  year={2026}
}
```

## License

Released under the [MIT License](LICENSE).
