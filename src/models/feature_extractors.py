"""
Feature extractors for acoustic landmark detection.

Supports mel-spectrogram, wav2vec2, HuBERT, and hybrid features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Tuple
from pathlib import Path


class MelFeatureExtractor(nn.Module):
    """
    Mel-spectrogram feature extractor.

    Wraps the preprocessing MelSpectrogramExtractor for use in nn.Module pipeline.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 400,
        hop_length: int = 160,
        f_min: float = 0.0,
        f_max: float = 8000.0,
        normalize: bool = True
    ):
        super().__init__()

        import torchaudio.transforms as T

        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.normalize = normalize

        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=2.0
        )

    @property
    def output_dim(self) -> int:
        return self.n_mels

    @property
    def frame_shift_ms(self) -> float:
        return self.hop_length / self.sample_rate * 1000

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract mel features from waveform.

        Args:
            waveform: Audio tensor of shape (batch, time) or (batch, 1, time)

        Returns:
            Mel features of shape (batch, num_frames, n_mels)
        """
        # Ensure correct shape
        if waveform.dim() == 3:
            waveform = waveform.squeeze(1)

        # Add channel dim for mel transform
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)

        # Compute mel spectrogram
        mel = self.mel_transform(waveform)  # (batch, 1, n_mels, time)

        # Log compression
        mel = torch.log(mel + 1e-9)

        # Remove channel dim and transpose
        mel = mel.squeeze(1).transpose(1, 2)  # (batch, time, n_mels)

        # Normalize per utterance
        if self.normalize:
            mean = mel.mean(dim=(1, 2), keepdim=True)
            std = mel.std(dim=(1, 2), keepdim=True)
            mel = (mel - mean) / (std + 1e-9)

        return mel


class Wav2Vec2FeatureExtractor(nn.Module):
    """
    Wav2Vec2 feature extractor using pre-trained model.

    Uses frozen wav2vec2 encoder to extract contextualized features.
    """

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base",
        freeze: bool = True,
        layer: int = -1
    ):
        """
        Initialize wav2vec2 feature extractor.

        Args:
            model_name: HuggingFace model name
            freeze: Whether to freeze the model weights
            layer: Which layer to extract features from (-1 = last)
        """
        super().__init__()

        from transformers import Wav2Vec2Model, Wav2Vec2Config

        self.model_name = model_name
        self.freeze = freeze
        self.layer = layer

        # Load pre-trained model
        self.model = Wav2Vec2Model.from_pretrained(model_name)

        if freeze:
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad = False

        # Get output dimension
        self._output_dim = self.model.config.hidden_size

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def frame_shift_ms(self) -> float:
        # wav2vec2 uses ~20ms frame shift
        return 20.0

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract wav2vec2 features from waveform.

        Args:
            waveform: Audio tensor of shape (batch, time) at 16kHz

        Returns:
            Features of shape (batch, num_frames, hidden_size)
        """
        if waveform.dim() == 3:
            waveform = waveform.squeeze(1)

        with torch.no_grad() if self.freeze else torch.enable_grad():
            outputs = self.model(
                waveform,
                output_hidden_states=True,
                return_dict=True
            )

            if self.layer == -1:
                features = outputs.last_hidden_state
            else:
                features = outputs.hidden_states[self.layer]

        return features


class HuBERTFeatureExtractor(nn.Module):
    """
    HuBERT feature extractor using pre-trained model.
    """

    def __init__(
        self,
        model_name: str = "facebook/hubert-base-ls960",
        freeze: bool = True,
        layer: int = -1
    ):
        """
        Initialize HuBERT feature extractor.

        Args:
            model_name: HuggingFace model name
            freeze: Whether to freeze the model weights
            layer: Which layer to extract features from (-1 = last)
        """
        super().__init__()

        from transformers import HubertModel

        self.model_name = model_name
        self.freeze = freeze
        self.layer = layer

        # Load pre-trained model
        self.model = HubertModel.from_pretrained(model_name)

        if freeze:
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad = False

        self._output_dim = self.model.config.hidden_size

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def frame_shift_ms(self) -> float:
        return 20.0

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract HuBERT features from waveform.

        Args:
            waveform: Audio tensor of shape (batch, time) at 16kHz

        Returns:
            Features of shape (batch, num_frames, hidden_size)
        """
        if waveform.dim() == 3:
            waveform = waveform.squeeze(1)

        with torch.no_grad() if self.freeze else torch.enable_grad():
            outputs = self.model(
                waveform,
                output_hidden_states=True,
                return_dict=True
            )

            if self.layer == -1:
                features = outputs.last_hidden_state
            else:
                features = outputs.hidden_states[self.layer]

        return features


class HybridFeatureExtractor(nn.Module):
    """
    Hybrid feature extractor combining mel-spectrogram and pre-trained features.
    """

    def __init__(
        self,
        pretrained_model: str = "wav2vec2",
        pretrained_model_name: Optional[str] = None,
        mel_config: Optional[dict] = None,
        freeze_pretrained: bool = True,
        fusion: str = "concat"
    ):
        """
        Initialize hybrid feature extractor.

        Args:
            pretrained_model: "wav2vec2" or "hubert"
            pretrained_model_name: HuggingFace model name
            mel_config: Configuration for mel extractor
            freeze_pretrained: Whether to freeze pre-trained model
            fusion: "concat" or "add"
        """
        super().__init__()

        self.fusion = fusion

        # Mel extractor
        mel_config = mel_config or {}
        self.mel_extractor = MelFeatureExtractor(**mel_config)

        # Pre-trained extractor
        if pretrained_model == "wav2vec2":
            model_name = pretrained_model_name or "facebook/wav2vec2-base"
            self.pretrained_extractor = Wav2Vec2FeatureExtractor(
                model_name=model_name,
                freeze=freeze_pretrained
            )
        elif pretrained_model == "hubert":
            model_name = pretrained_model_name or "facebook/hubert-base-ls960"
            self.pretrained_extractor = HuBERTFeatureExtractor(
                model_name=model_name,
                freeze=freeze_pretrained
            )
        else:
            raise ValueError(f"Unknown pretrained model: {pretrained_model}")

        # Compute output dimension
        if fusion == "concat":
            self._output_dim = self.mel_extractor.output_dim + self.pretrained_extractor.output_dim
        else:
            # Need projection for addition
            self._output_dim = self.pretrained_extractor.output_dim
            self.mel_proj = nn.Linear(
                self.mel_extractor.output_dim,
                self.pretrained_extractor.output_dim
            )

    @property
    def output_dim(self) -> int:
        return self._output_dim

    @property
    def frame_shift_ms(self) -> float:
        # Hybrid uses mel's frame shift since pretrained features are interpolated to match mel
        return self.mel_extractor.frame_shift_ms

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract hybrid features.

        Args:
            waveform: Audio tensor of shape (batch, time) at 16kHz

        Returns:
            Hybrid features
        """
        # Extract mel features
        mel_feats = self.mel_extractor(waveform)

        # Extract pre-trained features
        pretrained_feats = self.pretrained_extractor(waveform)

        # Align temporal dimensions
        # Pre-trained models typically have ~20ms frame shift, mel has ~10ms
        # Need to interpolate to match
        mel_len = mel_feats.shape[1]
        pretrained_len = pretrained_feats.shape[1]

        if mel_len != pretrained_len:
            # Interpolate pretrained to match mel
            pretrained_feats = F.interpolate(
                pretrained_feats.transpose(1, 2),
                size=mel_len,
                mode='linear',
                align_corners=False
            ).transpose(1, 2)

        # Fuse features
        if self.fusion == "concat":
            features = torch.cat([mel_feats, pretrained_feats], dim=-1)
        else:
            mel_proj = self.mel_proj(mel_feats)
            features = mel_proj + pretrained_feats

        return features


def create_feature_extractor(
    feature_type: str = "mel",
    **kwargs
) -> nn.Module:
    """
    Factory function to create feature extractor.

    Args:
        feature_type: "mel", "wav2vec2", "hubert", or "hybrid"
        **kwargs: Additional arguments for the extractor

    Returns:
        Feature extractor module
    """
    if feature_type == "mel":
        return MelFeatureExtractor(**kwargs)
    elif feature_type == "wav2vec2":
        return Wav2Vec2FeatureExtractor(**kwargs)
    elif feature_type == "hubert":
        return HuBERTFeatureExtractor(**kwargs)
    elif feature_type == "hybrid":
        return HybridFeatureExtractor(**kwargs)
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")


if __name__ == '__main__':
    # Test feature extractors
    print("Testing feature extractors...")

    batch_size = 2
    audio_length = 16000  # 1 second at 16kHz
    waveform = torch.randn(batch_size, audio_length)

    # Test mel extractor
    print("\n1. MelFeatureExtractor:")
    mel_extractor = MelFeatureExtractor()
    mel_feats = mel_extractor(waveform)
    print(f"   Input shape: {waveform.shape}")
    print(f"   Output shape: {mel_feats.shape}")
    print(f"   Output dim: {mel_extractor.output_dim}")

    # Test wav2vec2 (requires transformers)
    try:
        print("\n2. Wav2Vec2FeatureExtractor:")
        wav2vec_extractor = Wav2Vec2FeatureExtractor()
        wav2vec_feats = wav2vec_extractor(waveform)
        print(f"   Input shape: {waveform.shape}")
        print(f"   Output shape: {wav2vec_feats.shape}")
        print(f"   Output dim: {wav2vec_extractor.output_dim}")
    except Exception as e:
        print(f"   Skipped (transformers not installed): {e}")

    # Test HuBERT
    try:
        print("\n3. HuBERTFeatureExtractor:")
        hubert_extractor = HuBERTFeatureExtractor()
        hubert_feats = hubert_extractor(waveform)
        print(f"   Input shape: {waveform.shape}")
        print(f"   Output shape: {hubert_feats.shape}")
        print(f"   Output dim: {hubert_extractor.output_dim}")
    except Exception as e:
        print(f"   Skipped (transformers not installed): {e}")

    # Test hybrid
    try:
        print("\n4. HybridFeatureExtractor:")
        hybrid_extractor = HybridFeatureExtractor(pretrained_model="wav2vec2")
        hybrid_feats = hybrid_extractor(waveform)
        print(f"   Input shape: {waveform.shape}")
        print(f"   Output shape: {hybrid_feats.shape}")
        print(f"   Output dim: {hybrid_extractor.output_dim}")
    except Exception as e:
        print(f"   Skipped: {e}")
