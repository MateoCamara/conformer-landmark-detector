"""
Export a trained checkpoint to a HuggingFace-ready model directory.

Produces: model.safetensors + config.json + thresholds.json + README.md (model card).

Usage:
    python scripts/export_to_hf.py \
        --checkpoint outputs/base_real/best_model.pt \
        --variant base \
        --metrics outputs/evaluation/base_real_test/metrics_summary.json \
        --out-dir exports/conformer-landmark-detector
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import json

from src.utils.hub import save_hf_checkpoint, THRESHOLDS_FILE

LANDMARK_ORDER = ['V', 'G', 'Sc', 'Sr', 'Fc', 'Fr', 'Nc', 'Nr']

LANDMARK_DESCRIPTIONS = {
    'V': 'Vowel — peak of vowel/sonorant',
    'G': 'Glide — vowel/consonant transition',
    'Sc': 'Stop closure',
    'Sr': 'Stop release burst',
    'Fc': 'Fricative closure (frication onset)',
    'Fr': 'Fricative release (frication offset)',
    'Nc': 'Nasal closure (murmur onset)',
    'Nr': 'Nasal release (murmur offset)',
}

REPO_NAMES = {
    'base': 'mcamara/conformer-landmark-detector',
    'pretrained': 'mcamara/conformer-landmark-detector-synthetic-pretrained',
}

VARIANT_BLURBS = {
    'base': (
        "This is the **base** variant, trained only on the real manually-annotated "
        "corpus (1,839 recordings: 678 VCV syllables + 1,161 English words, 3 speakers). "
        "A variant pretrained on ~265k synthetic words is available at "
        "[conformer-landmark-detector-synthetic-pretrained]"
        "(https://huggingface.co/mcamara/conformer-landmark-detector-synthetic-pretrained)."
    ),
    'pretrained': (
        "This is the **synthetic-pretrained** variant: first pretrained on ~265k "
        "synthetic English words with automatically-detected landmarks "
        "([all-words-in-english-with-pink-trombone]"
        "(https://huggingface.co/datasets/mcamara/all-words-in-english-with-pink-trombone) "
        "and [vtl-speech-landmarks]"
        "(https://huggingface.co/datasets/mcamara/vtl-speech-landmarks)), then "
        "fine-tuned on the real manually-annotated corpus (1,839 recordings). "
        "The base variant without pretraining is available at "
        "[conformer-landmark-detector]"
        "(https://huggingface.co/mcamara/conformer-landmark-detector). "
        "The pretraining-only checkpoint (before fine-tuning) is included under "
        "`pretrain_only/`."
    ),
}


def build_model_card(variant: str, metrics: dict, thresholds: dict) -> str:
    repo = REPO_NAMES[variant]
    macro_f1 = metrics.get('macro_f1_20ms')

    datasets_yaml = ""
    if variant == 'pretrained':
        datasets_yaml = (
            "datasets:\n"
            "- mcamara/all-words-in-english-with-pink-trombone\n"
            "- mcamara/vtl-speech-landmarks\n"
        )

    # Per-class metrics table
    rows = []
    for name in LANDMARK_ORDER:
        p = metrics.get('precision_20ms', {}).get(name)
        r = metrics.get('recall_20ms', {}).get(name)
        f = metrics.get('f1_20ms', {}).get(name)
        thr = thresholds.get(name)
        if p is None:
            continue
        rows.append(
            f"| {name} | {LANDMARK_DESCRIPTIONS[name]} | {p:.3f} | {r:.3f} | {f:.3f} | "
            f"{thr:.2f} |" if thr is not None else
            f"| {name} | {LANDMARK_DESCRIPTIONS[name]} | {p:.3f} | {r:.3f} | {f:.3f} | - |"
        )
    metrics_table = "\n".join(rows)

    model_index = ""
    if macro_f1 is not None:
        model_index = f"""model-index:
- name: {repo.split('/')[-1]}
  results:
  - task:
      type: audio-classification
      name: Acoustic landmark detection
    dataset:
      type: mcamara/landmark-vcv-words
      name: VCV + English words corpus (manual Praat annotations)
      split: test
    metrics:
    - type: f1
      name: Macro F1 @ 20 ms tolerance
      value: {macro_f1:.3f}
"""

    return f"""---
license: mit
library_name: pytorch
pipeline_tag: audio-classification
tags:
- audio
- speech
- phonetics
- acoustic-landmarks
- landmark-detection
- conformer
language:
- en
{datasets_yaml}{model_index}---

# Conformer Acoustic Landmark Detector{' (synthetic pretraining)' if variant == 'pretrained' else ''}

Frame-level detector of **acoustic landmarks** (Stevens, 2002) in speech audio:
abrupt acoustic events tied to articulatory gestures. Given a waveform, the
model outputs per-frame probabilities (10 ms resolution) for 8 landmark types
plus background, from which landmark times are extracted by per-class peak
picking.

{VARIANT_BLURBS[variant]}

## Landmark types

| Type | Description | Precision | Recall | F1@20ms | Threshold |
|------|-------------|-----------|--------|---------|-----------|
{metrics_table}

**Macro F1 @ 20 ms tolerance (held-out test set): {macro_f1:.3f}**
{'' if macro_f1 is None else ''}
Precision/recall/F1 are landmark-level at ±20 ms tolerance on a held-out test
split (10%, speaker-stratified). Detection thresholds were tuned per class on a
separate validation split (10%) — the test set was never used for model
selection or threshold tuning.

## Architecture

Conformer encoder (12 blocks, d_model 256, 4 heads, FF 1024, conv kernel 31)
over 80-band log-mel spectrograms (16 kHz, 25 ms window, 10 ms hop), with a
linear classification head over 9 classes. ~18.3M parameters. Trained with
**Gaussian soft labels** (per-class σ: V 20 ms, G 15 ms, Fc/Fr 12 ms,
Sc/Sr/Nc/Nr 10 ms), class-weighted cross-entropy and label smoothing 0.1.

## Usage

With the training repository ([MateoCamara/conformer-landmark-detector](https://github.com/MateoCamara/conformer-landmark-detector)):

```bash
pip install -r requirements.txt
python scripts/predict.py --audio path/to/audio.wav --checkpoint {repo}
```

Or programmatically:

```python
from src.utils.hub import load_landmark_model

model, config, thresholds = load_landmark_model("{repo}", device="cuda")
# model: LandmarkClassifier over (batch, frames, 80) log-mel features
# config: mel front-end + label map + sigmas; thresholds: per-class operating points
```

The output JSON of `predict.py` contains `{{type, time_ms, confidence}}` entries.

## Files

- `model.safetensors` — model weights
- `config.json` — architecture, mel front-end, label map, soft-label sigmas
- `thresholds.json` — per-class detection thresholds tuned on validation
{'- `pretrain_only/model.safetensors` — checkpoint after synthetic pretraining, before fine-tuning' if variant == 'pretrained' else ''}

## Citation

```bibtex
@inproceedings{{camara2026conformer-landmarks,
  title={{Conformer-based Acoustic Landmark Detection}},
  author={{C\\'amara, Mateo}},
  booktitle={{Interspeech}},
  year={{2026}}
}}
```

## References

- Stevens, K. N. (2002). Toward a model for lexical access based on acoustic
  landmarks and distinctive features. *JASA*, 111(4), 1872-1891.
- Gulati, A., et al. (2020). Conformer: Convolution-augmented Transformer for
  Speech Recognition. *Interspeech 2020*.
"""


def main():
    parser = argparse.ArgumentParser(description='Export checkpoint for HuggingFace')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--variant', choices=['base', 'pretrained'], required=True)
    parser.add_argument('--metrics', type=str, required=True,
                        help='metrics_summary.json from evaluate_model.py on the TEST split')
    parser.add_argument('--thresholds', type=str, default=None,
                        help='thresholds.json (default: alongside checkpoint)')
    parser.add_argument('--out-dir', type=str, required=True)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    thresholds_path = Path(args.thresholds) if args.thresholds \
        else checkpoint_path.parent / THRESHOLDS_FILE
    if not thresholds_path.exists():
        raise FileNotFoundError(
            f"{thresholds_path} not found — run evaluate_model.py --split val "
            f"--optimize-thresholds first"
        )
    with open(thresholds_path, encoding='utf-8') as f:
        thresholds_by_idx = {int(k): float(v) for k, v in json.load(f).items()}

    with open(args.metrics, encoding='utf-8') as f:
        metrics = json.load(f)
    if metrics.get('split') != 'test':
        print(f"WARNING: metrics file is from split '{metrics.get('split')}', expected 'test'")

    out_dir = save_hf_checkpoint(checkpoint_path, args.out_dir, thresholds=thresholds_by_idx)

    # Thresholds by class name for the card table
    from src.data.textgrid_parser import IDX_TO_LANDMARK
    thresholds_by_name = {IDX_TO_LANDMARK[k]: v for k, v in thresholds_by_idx.items()
                          if k in IDX_TO_LANDMARK}

    card = build_model_card(args.variant, metrics, thresholds_by_name)
    with open(out_dir / 'README.md', 'w', encoding='utf-8') as f:
        f.write(card)

    print(f"Export complete: {out_dir}")
    for p in sorted(out_dir.iterdir()):
        print(f"  {p.name} ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == '__main__':
    main()
