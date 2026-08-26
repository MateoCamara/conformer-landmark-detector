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
from src.evaluation.post_processing import extract_landmarks_from_probs
from src.utils.hub import load_landmark_model


# Legacy per-class detection thresholds (F1-optimized at 20 ms tolerance).
# Used only when the checkpoint does not bundle a thresholds.json.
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


def predict(audio_path, checkpoint_path, device='cpu',
            min_distance_frames=3, fallback_threshold=0.5):
    """
    Detect landmarks in a single audio file. Returns a list of dicts.

    checkpoint_path may be a local .pt checkpoint, a hub export directory, or a
    HuggingFace repo id (e.g. "mcamara/conformer-landmark-detector").
    """
    model, hub_config, thresholds = load_landmark_model(checkpoint_path, device=device)
    if thresholds is None:
        thresholds = OPTIMAL_THRESHOLDS

    # Mel front-end exactly as declared by the model's config.
    mel_cfg = dict(hub_config.get('mel', {}))
    extractor = MelSpectrogramExtractor(**mel_cfg)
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
        per_class_threshold=thresholds,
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
                        help='Local .pt checkpoint, hub export dir, or HuggingFace '
                             'repo id (e.g. mcamara/conformer-landmark-detector).')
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
