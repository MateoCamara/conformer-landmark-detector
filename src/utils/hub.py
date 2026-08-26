"""
HuggingFace Hub export/import for the Conformer landmark detector.

A published model directory (or HF repo) contains:
  model.safetensors  weights only (~70 MB)
  config.json        everything needed to rebuild the model: architecture,
                     mel front-end, label map, soft-label sigmas, frame shift
  thresholds.json    per-class detection thresholds tuned on the validation set

load_landmark_model() accepts a local .pt training checkpoint, a local export
directory, or a HuggingFace repo id (e.g. "mcamara/conformer-landmark-detector").
"""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch

from ..data.preprocessing import SIGMA_MS
from ..data.textgrid_parser import IDX_TO_LANDMARK
from ..models.classifier import create_model

MODEL_FILE = 'model.safetensors'
CONFIG_FILE = 'config.json'
THRESHOLDS_FILE = 'thresholds.json'

# Architecture kwargs accepted by create_model / LandmarkClassifier
_ARCH_KEYS = (
    'input_dim', 'd_model', 'num_layers', 'num_heads', 'd_ff',
    'conv_kernel_size', 'num_classes', 'dropout', 'attention_dropout',
    'classifier_dropout'
)

_DEFAULT_MEL = {
    'sample_rate': 16000, 'n_mels': 80, 'n_fft': 400, 'hop_length': 160,
    'f_min': 0.0, 'f_max': 8000.0, 'normalize': True, 'log_mel': True
}


def build_hub_config(train_config: Dict) -> Dict:
    """Derive the standalone hub config.json from a training config dict."""
    model_cfg = dict(train_config.get('model', {}))
    arch = {k: model_cfg[k] for k in _ARCH_KEYS if k in model_cfg and model_cfg[k] is not None}
    mel = dict(_DEFAULT_MEL)
    mel.update({k: v for k, v in train_config.get('mel', {}).items() if v is not None})
    frame_shift_ms = 1000.0 * mel['hop_length'] / mel['sample_rate']
    return {
        'architecture': 'conformer-landmark-detector',
        'model_type': model_cfg.get('model_type', 'single'),
        'feature_type': model_cfg.get('feature_type', 'mel'),
        'model': arch,
        'mel': mel,
        'labels': {str(i): name for i, name in IDX_TO_LANDMARK.items()},
        'sigma_ms': dict(SIGMA_MS),
        'frame_shift_ms': frame_shift_ms
    }


def save_hf_checkpoint(
    checkpoint_path: Union[str, Path],
    out_dir: Union[str, Path],
    thresholds: Optional[Dict[int, float]] = None,
    train_config: Optional[Dict] = None
) -> Path:
    """
    Convert a training checkpoint (.pt) to a hub-ready directory.

    Args:
        checkpoint_path: outputs/<exp>/best_model.pt (must embed 'config'
            unless train_config is passed explicitly)
        out_dir: destination directory (created if needed)
        thresholds: per-class detection thresholds {class_idx: threshold}
        train_config: training config dict override
    """
    from safetensors.torch import save_file

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    config = train_config or checkpoint.get('config')
    if config is None:
        raise ValueError(
            f"{checkpoint_path} has no embedded config; pass train_config explicitly"
        )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # safetensors requires contiguous tensors
    state_dict = {k: v.contiguous() for k, v in state_dict.items()}
    save_file(state_dict, str(out_dir / MODEL_FILE))

    hub_config = build_hub_config(config)
    if 'metrics' in checkpoint and isinstance(checkpoint['metrics'], dict):
        hub_config['val_metrics'] = {
            k: round(float(v), 4) for k, v in checkpoint['metrics'].items()
            if isinstance(v, (int, float))
        }
    with open(out_dir / CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(hub_config, f, indent=2)

    if thresholds is not None:
        with open(out_dir / THRESHOLDS_FILE, 'w', encoding='utf-8') as f:
            json.dump({str(k): float(v) for k, v in thresholds.items()}, f, indent=2)

    return out_dir


def _build_from_hub_config(hub_config: Dict):
    arch = dict(hub_config['model'])
    input_dim = arch.pop('input_dim', 80)
    return create_model(
        model_type=hub_config.get('model_type', 'single'),
        feature_dim=input_dim,
        **arch
    )


def load_landmark_model(
    source: Union[str, Path],
    device: str = 'cpu'
) -> Tuple[torch.nn.Module, Dict, Optional[Dict[int, float]]]:
    """
    Load a landmark detector from:
      - a local training checkpoint (.pt with embedded config),
      - a local export directory (model.safetensors + config.json), or
      - a HuggingFace Hub repo id ("user/repo").

    Returns:
        (model in eval mode on device, hub config dict, thresholds or None)
    """
    source = str(source)
    path = Path(source)

    if path.is_file() and path.suffix == '.pt':
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        config = checkpoint.get('config')
        if config is None:
            raise ValueError(f"{source} has no embedded config")
        hub_config = build_hub_config(config)
        state_dict = checkpoint['model_state_dict']
        thresholds = None
    else:
        if path.is_dir():
            model_file = path / MODEL_FILE
            config_file = path / CONFIG_FILE
            thresholds_file = path / THRESHOLDS_FILE
        else:
            # Treat as a HuggingFace repo id
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import EntryNotFoundError
            model_file = Path(hf_hub_download(source, MODEL_FILE))
            config_file = Path(hf_hub_download(source, CONFIG_FILE))
            try:
                thresholds_file = Path(hf_hub_download(source, THRESHOLDS_FILE))
            except EntryNotFoundError:
                thresholds_file = Path('__missing__')

        from safetensors.torch import load_file
        with open(config_file, encoding='utf-8') as f:
            hub_config = json.load(f)
        state_dict = load_file(str(model_file))
        thresholds = None
        if thresholds_file.exists():
            with open(thresholds_file, encoding='utf-8') as f:
                thresholds = {int(k): float(v) for k, v in json.load(f).items()}

    model = _build_from_hub_config(hub_config)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model, hub_config, thresholds
