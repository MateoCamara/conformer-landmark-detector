# Acoustic Landmark Detection System

A deep learning system for detecting acoustic landmarks in speech audio, based on Kenneth Stevens' theory of distinctive features in phonetics.

## Pretrained models

Two trained models are published on HuggingFace (weights in safetensors, with the
architecture config and per-class detection thresholds bundled):

| Model | Training | Test macro F1@20ms | Link |
|-------|----------|--------------------|------|
| **conformer-landmark-detector** | Real annotated corpus only | **0.789** | [🤗 mcamara/conformer-landmark-detector](https://huggingface.co/mcamara/conformer-landmark-detector) |
| conformer-landmark-detector-synthetic-pretrained | Synthetic pretraining (~225k words) + fine-tuning on the real corpus | 0.784 | [🤗 mcamara/conformer-landmark-detector-synthetic-pretrained](https://huggingface.co/mcamara/conformer-landmark-detector-synthetic-pretrained) |

Use them directly by repo id — the weights are downloaded automatically:

```bash
pip install -r requirements.txt
python scripts/predict.py --audio path/to/audio.wav \
    --checkpoint mcamara/conformer-landmark-detector
```

The synthetic-pretrained variant is slightly better on consonantal landmarks
(Fr 0.92, Nc 0.89, Sr 0.87) and worse on vowels; its repo also includes the
pretraining-only checkpoint (before fine-tuning) under `pretrain_only/`.
Synthetic pretraining data: [all-words-in-english-with-pink-trombone](https://huggingface.co/datasets/mcamara/all-words-in-english-with-pink-trombone)
and [vtl-speech-landmarks](https://huggingface.co/datasets/mcamara/vtl-speech-landmarks).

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
| Total parameters | ~18.3M |

### Why Conformer?

1. **Local + Global Context**: Convolution captures local acoustic patterns (formant transitions, bursts) while attention captures long-range dependencies (coarticulation effects)
2. **Position-aware**: Sinusoidal positional encoding helps the model understand temporal structure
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
| Learning rate | 1e-4 (3e-5–1e-4 for fine-tuning) |
| Weight decay | 0.01 |
| Scheduler | Linear warmup + single-cycle cosine (per step) |
| Batch size | 32 (128 for synthetic pretraining) |
| Epochs | 100 (early stopping on validation landmark F1) |
| Gradient clipping | 1.0 |
| Mixed precision (AMP) | bf16 |

### Training Details

- **Dataset**: 1,839 audio files (678 VCV syllables + 1,161 real words), 3 speakers
- **Split**: 80% train / 10% validation / 10% test, stratified by speaker
  (`configs/real_split_seed42.json`). Early stopping and model selection use the
  validation split; the test split is only touched once, for the final numbers.
- **Best base model**: epoch 45 (early stopped at epoch 60)

### Synthetic pretraining

The synthetic-pretrained variant is first trained on ~225k synthesized English
words with automatically detected landmarks (Pink Trombone + VocalTractLab
datasets, see the models table above), then fine-tuned on the real corpus:

```bash
# 1. Precompute log-mel features for the synthetic corpora (~5 GB on disk)
python scripts/precompute_synthetic_features.py --source all

# 2. Pretrain on the synthetic pool (batch 128, ~20 min on an RTX 5090)
python scripts/pretrain_synthetic.py --config configs/pretrain_synthetic.yaml

# 3. Fine-tune on the real corpus
python scripts/train.py --config configs/finetune_real.yaml
```

## Results

Landmark-level metrics at 20 ms tolerance on the held-out **test** split.
Per-class detection thresholds are tuned on the **validation** split only
(stored as `thresholds.json` alongside each model) — the test set is never used
for model selection or threshold tuning.

### Base model (real data only)

| Landmark | Precision | Recall | F1 Score | Threshold |
|----------|-----------|--------|----------|-----------|
| V | 0.545 | 0.532 | 0.538 | 0.45 |
| G | 0.743 | 0.647 | 0.692 | 0.75 |
| **Sc** | 0.826 | 0.849 | **0.837** | 0.30 |
| **Sr** | 0.849 | 0.854 | **0.852** | 0.40 |
| Fc | 0.833 | 0.787 | 0.809 | 0.55 |
| **Fr** | 0.867 | 0.867 | **0.867** | 0.50 |
| **Nc** | 0.824 | 0.955 | **0.884** | 0.65 |
| Nr | 0.826 | 0.844 | 0.835 | 0.70 |
| **Macro** | 0.789 | 0.792 | **0.789** | - |

### Synthetic-pretrained + fine-tuned model

| Landmark | Precision | Recall | F1 Score | Threshold |
|----------|-----------|--------|----------|-----------|
| V | 0.505 | 0.440 | 0.470 | 0.50 |
| G | 0.743 | 0.647 | 0.692 | 0.75 |
| Sc | 0.803 | 0.887 | 0.843 | 0.10 |
| **Sr** | 0.854 | 0.886 | **0.870** | 0.40 |
| Fc | 0.837 | 0.809 | 0.823 | 0.35 |
| **Fr** | 0.932 | 0.911 | **0.921** | 0.10 |
| **Nc** | 0.840 | 0.955 | **0.894** | 0.60 |
| Nr | 0.786 | 0.733 | 0.759 | 0.60 |
| **Macro** | 0.787 | 0.784 | **0.784** | - |

### Key Observations

1. **Consonantal landmarks perform best** — stops, fricatives and nasal
   closures all reach F1 0.81–0.92; clear acoustic boundaries make detection easier.
2. **Vowels (V) remain the hardest class** — more timing variability in the
   annotations (the soft-label σ for V is accordingly the widest, 20 ms).
3. **Synthetic pretraining trades vowels for consonants**: it improves Fr
   (+0.05), Sr, Fc and Nc, but degrades V (−0.07) and Nr — the automatic
   energy-based V landmarks of the synthetic corpora do not match manual vowel
   annotation criteria. Overall it does **not** beat direct training (0.784 vs
   0.789 macro F1).

> **Note on earlier numbers**: results previously reported here (overall F1
> 0.704) came from a legacy model evaluated with thresholds tuned on the test
> set itself and a 90/10 split whose "validation" was the test set. The current
> protocol is stricter, so numbers are not directly comparable.

## Usage

### Training

```bash
# Base model (real data only)
python scripts/train.py --config configs/base_real.yaml

# Custom config / experiment preset
python scripts/train.py --config configs/custom.yaml
python scripts/train.py --preset e1_mel_single
```

### Evaluation

```bash
# 1. Tune per-class thresholds on the validation split (writes thresholds.json)
python scripts/evaluate_model.py --checkpoint outputs/base_real/best_model.pt \
    --split val --optimize-thresholds

# 2. Final metrics on the held-out test split
python scripts/evaluate_model.py --checkpoint outputs/base_real/best_model.pt \
    --split test
```

### Inference

Detect landmarks in a single audio file and write them to JSON. The checkpoint
can be a local `.pt` file, an exported model directory, or a HuggingFace repo id:

```bash
python scripts/predict.py \
    --audio path/to/audio.wav \
    --checkpoint mcamara/conformer-landmark-detector \
    --output predictions.json
```

The output JSON contains a `landmarks` list of `{type, time_ms, confidence}`
entries, using the per-class detection thresholds tuned at 20 ms tolerance.

### Publishing weights

```bash
python scripts/export_to_hf.py --checkpoint outputs/base_real/best_model.pt \
    --variant base --metrics outputs/evaluation/base_real_test/metrics_summary.json \
    --out-dir exports/conformer-landmark-detector
python scripts/upload_to_hf.py --folder exports/conformer-landmark-detector \
    --repo mcamara/conformer-landmark-detector
```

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
│   ├── data/             # Data loading, preprocessing, synthetic dataset
│   ├── models/           # Conformer model architecture
│   ├── training/         # Training loop, losses, metrics, schedulers
│   ├── evaluation/       # Post-processing
│   └── utils/            # Config, seeding, HuggingFace hub I/O
├── scripts/
│   ├── train.py                          # Training on the real corpus
│   ├── precompute_synthetic_features.py  # Mel precompute for synthetic corpora
│   ├── pretrain_synthetic.py             # Synthetic pretraining
│   ├── evaluate_model.py                 # Evaluation + threshold tuning
│   ├── predict.py                        # Inference on a single file
│   ├── export_to_hf.py / upload_to_hf.py # Publish weights to HuggingFace
│   └── eda.py                            # Exploratory data analysis
├── configs/
│   ├── base_real.yaml            # Base model
│   ├── pretrain_synthetic.yaml   # Synthetic pretraining
│   ├── finetune_real.yaml        # Fine-tuning after pretraining
│   └── real_split_seed42.json    # Canonical train/val/test split
└── outputs/                      # Checkpoints and evaluation artifacts (gitignored)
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
@inproceedings{camara2026detector,
  title={Acoustic Landmark Detector based on {Conformer} and {HuBERT}},
  author={C{\'a}mara, Mateo and Blanco, Jos{\'e} Luis and Godino-Llorente, Juan Ignacio and Choi, Jeung-Yoon and Shattuck-Hufnagel, Stefanie},
  booktitle={Interspeech 2026},
  pages={1544--1548},
  year={2026},
  doi={10.21437/Interspeech.2026-1386}
}
```

Paper page with audio examples: <https://mateocamara.github.io/acoustic-landmarks/>.

## License

Released under the [MIT License](LICENSE).
