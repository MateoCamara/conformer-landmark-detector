"""
Run acoustic-landmark inference on a single audio file.

Loads a trained Conformer landmark detector, extracts a mel-spectrogram from the
input audio, runs the model, and writes the detected landmarks to a JSON file.

Example:
    python scripts/predict.py \
        --audio path/to/audio.wav \
        --checkpoint outputs/landmark_detector/best_model.pt \
        --output predictions.json
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F

from src.data.preprocessing import MelSpectrogramExtractor
from src.data.textgrid_parser import IDX_TO_LANDMARK
from src.models.classifier import LandmarkClassifier
from src.evaluation.post_processing import extract_landmarks_from_probs


# Per-class detection thresholds tuned by F1 optimization at 20 ms tolerance
# (same values used in scripts/evaluate_model.py).
OPTIMAL_THRESHOLDS = {
    1: 0.35,  # V  - Vowel
    2: 0.35,  # G  - Glide
    3: 0.30,  # Sc - Stop closure
    4: 0.30,  # Sr - Stop release
    5: 0.75,  # Fc - Fricative closure
    6: 0.45,  # Fr - Fricative release
    7: 0.90,  # Nc - Nasal closure
    8: 0.85,  # Nr - Nasal release
}


def load_model(checkpoint_path, device='cpu'):
    """Load a trained LandmarkClassifier from a checkpoint.

    Mirrors the architecture used in scripts/evaluate_model.py. If the checkpoint
    stores a model config, its architecture fields override the defaults.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Default architecture (the published ~15M-parameter model).
    arch = dict(
        input_dim=80, d_model=256, num_layers=12, num_heads=4, d_ff=1024,
        conv_kernel_size=31, num_classes=9, dropout=0.1,
        attention_dropout=0.1, classifier_dropout=0.3,
    )

    # Honor an embedded model config if one was saved with the checkpoint.
    cfg = checkpoint.get('config') if isinstance(checkpoint, dict) else None
    model_cfg = (cfg or {}).get('model') if isinstance(cfg, dict) else None
    if isinstance(model_cfg, dict):
        for key in arch:
            if key in model_cfg and model_cfg[key] is not None:
                arch[key] = model_cfg[key]

    model = LandmarkClassifier(**arch)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    return model


def predict(audio_path, checkpoint_path, device='cpu',
            min_distance_frames=3, fallback_threshold=0.5):
    """Detect landmarks in a single audio file. Returns a list of dicts."""
    model = load_model(checkpoint_path, device)

    # Mel features (defaults match the training configuration: 16 kHz, 80 mels,
    # 25 ms window, 10 ms hop). Shape: (num_frames, n_mels).
    extractor = MelSpectrogramExtractor()
    mel = extractor.extract_from_file(audio_path)

    mel = mel.unsqueeze(0).to(device)  # (1, num_frames, n_mels)
    with torch.no_grad():
        probs = F.softmax(model(mel), dim=-1)
    probs = probs.squeeze(0).cpu()

    # (time_sec, class_idx, confidence) per detected landmark.
    raw = extract_landmarks_from_probs(
        probs.unsqueeze(0),
        frame_shift_ms=extractor.frame_shift * 1000,
        threshold=fallback_threshold,
        min_distance_frames=min_distance_frames,
        per_class_threshold=OPTIMAL_THRESHOLDS,
    )[0]

    landmarks = [
        {
            'type': IDX_TO_LANDMARK.get(class_idx, str(class_idx)),
            'time_ms': round(time_sec * 1000, 2),
            'confidence': round(float(conf), 4),
        }
        for time_sec, class_idx, conf in sorted(raw, key=lambda x: x[0])
    ]
    return landmarks


def main():
    parser = argparse.ArgumentParser(
        description='Detect acoustic landmarks in an audio file.')
    parser.add_argument('--audio', type=str, required=True,
                        help='Path to the input audio file (WAV).')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to the trained model checkpoint (.pt).')
    parser.add_argument('--output', type=str, default=None,
                        help='Path to write the predictions JSON '
                             '(default: <audio>.landmarks.json).')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Torch device to run on.')
    parser.add_argument('--min-distance-frames', type=int, default=3,
                        help='Minimum spacing between detected peaks (frames).')
    args = parser.parse_args()

    audio_path = Path(args.audio)
    output_path = Path(args.output) if args.output else \
        audio_path.with_suffix('.landmarks.json')

    landmarks = predict(
        audio_path, args.checkpoint, device=args.device,
        min_distance_frames=args.min_distance_frames,
    )

    result = {
        'audio': str(audio_path),
        'checkpoint': str(args.checkpoint),
        'num_landmarks': len(landmarks),
        'landmarks': landmarks,
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Detected {len(landmarks)} landmarks -> {output_path}")
    for lm in landmarks:
        print(f"  {lm['type']:>3}  {lm['time_ms']:>8.2f} ms  (conf={lm['confidence']:.3f})")


if __name__ == '__main__':
    main()
