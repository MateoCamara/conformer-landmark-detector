"""
Classification models for acoustic landmark detection.

Supports single multi-class and per-category model architectures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Tuple

from .conformer import ConformerEncoder, LandmarkDetectionHead


class LandmarkClassifier(nn.Module):
    """
    Single multi-class classifier for all landmark types.

    This is the recommended approach for the landmark detection task.
    """

    def __init__(
        self,
        input_dim: int = 80,
        d_model: int = 256,
        num_layers: int = 12,
        num_heads: int = 4,
        d_ff: int = 1024,
        conv_kernel_size: int = 31,
        num_classes: int = 9,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        classifier_dropout: float = 0.3
    ):
        """
        Initialize the landmark classifier.

        Args:
            input_dim: Input feature dimension
            d_model: Model dimension
            num_layers: Number of Conformer layers
            num_heads: Number of attention heads
            d_ff: Feed-forward dimension
            conv_kernel_size: Convolution kernel size
            num_classes: Number of output classes (background + landmarks)
            dropout: General dropout rate
            attention_dropout: Attention dropout rate
            classifier_dropout: Classifier head dropout
        """
        super().__init__()

        self.num_classes = num_classes

        # Conformer encoder
        self.encoder = ConformerEncoder(
            input_dim=input_dim,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            conv_kernel_size=conv_kernel_size,
            dropout=dropout,
            attention_dropout=attention_dropout
        )

        # Classification head
        self.classifier = LandmarkDetectionHead(
            d_model=d_model,
            num_classes=num_classes,
            dropout=classifier_dropout
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input features of shape (batch, seq_len, input_dim)
            mask: Optional attention mask

        Returns:
            Logits of shape (batch, seq_len, num_classes)
        """
        encoded = self.encoder(x, mask)
        logits = self.classifier(encoded)
        return logits

    def predict_probs(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get class probabilities."""
        logits = self.forward(x, mask)
        return F.softmax(logits, dim=-1)

    def predict_classes(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get predicted class indices."""
        logits = self.forward(x, mask)
        return logits.argmax(dim=-1)


class SingleClassModel(nn.Module):
    """
    Alias for LandmarkClassifier.

    Used for clarity in experiment configurations.
    """

    def __init__(self, **kwargs):
        super().__init__()
        self.model = LandmarkClassifier(**kwargs)

    def forward(self, x, mask=None):
        return self.model(x, mask)

    def predict_probs(self, x, mask=None):
        return self.model.predict_probs(x, mask)


class CategoryClassifier(nn.Module):
    """
    Classifier for a single landmark category.

    Used by PerCategoryModels to create separate classifiers for
    vowels, glides, stops, fricatives, and nasals.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        conv_kernel_size: int,
        num_classes: int,  # 2 for binary, 3 for closure/release + background
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        classifier_dropout: float = 0.3
    ):
        super().__init__()

        self.num_classes = num_classes

        # Smaller encoder for category-specific model
        self.encoder = ConformerEncoder(
            input_dim=input_dim,
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            d_ff=d_ff,
            conv_kernel_size=conv_kernel_size,
            dropout=dropout,
            attention_dropout=attention_dropout
        )

        self.classifier = LandmarkDetectionHead(
            d_model=d_model,
            num_classes=num_classes,
            dropout=classifier_dropout
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        encoded = self.encoder(x, mask)
        return self.classifier(encoded)


class PerCategoryModels(nn.Module):
    """
    Per-category models for landmark detection.

    Creates 5 separate models:
    - Vowel (V): Binary classification
    - Glide (G): Binary classification
    - Stop (Sc, Sr): 3-class (background, closure, release)
    - Fricative (Fc, Fr): 3-class
    - Nasal (Nc, Nr): 3-class

    Each model is smaller than the single multi-class model.
    """

    # Category definitions
    CATEGORIES = {
        'vowel': {'landmarks': ['V'], 'num_classes': 2},      # background, V
        'glide': {'landmarks': ['G'], 'num_classes': 2},      # background, G
        'stop': {'landmarks': ['Sc', 'Sr'], 'num_classes': 3},    # background, Sc, Sr
        'fricative': {'landmarks': ['Fc', 'Fr'], 'num_classes': 3},
        'nasal': {'landmarks': ['Nc', 'Nr'], 'num_classes': 3}
    }

    def __init__(
        self,
        input_dim: int = 80,
        d_model: int = 128,  # Smaller per model
        num_layers: int = 6,  # Fewer layers per model
        num_heads: int = 4,
        d_ff: int = 512,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        classifier_dropout: float = 0.3,
        shared_encoder: bool = False
    ):
        """
        Initialize per-category models.

        Args:
            shared_encoder: If True, share encoder across all categories
        """
        super().__init__()

        self.shared_encoder = shared_encoder

        if shared_encoder:
            # Single shared encoder
            self.encoder = ConformerEncoder(
                input_dim=input_dim,
                d_model=d_model,
                num_layers=num_layers,
                num_heads=num_heads,
                d_ff=d_ff,
                conv_kernel_size=conv_kernel_size,
                dropout=dropout,
                attention_dropout=attention_dropout
            )

            # Separate classification heads
            self.classifiers = nn.ModuleDict({
                cat: LandmarkDetectionHead(
                    d_model=d_model,
                    num_classes=info['num_classes'],
                    dropout=classifier_dropout
                )
                for cat, info in self.CATEGORIES.items()
            })
        else:
            # Separate models for each category
            self.models = nn.ModuleDict({
                cat: CategoryClassifier(
                    input_dim=input_dim,
                    d_model=d_model,
                    num_layers=num_layers,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    conv_kernel_size=conv_kernel_size,
                    num_classes=info['num_classes'],
                    dropout=dropout,
                    attention_dropout=attention_dropout,
                    classifier_dropout=classifier_dropout
                )
                for cat, info in self.CATEGORIES.items()
            })

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through all category models.

        Args:
            x: Input features
            mask: Optional attention mask

        Returns:
            Dictionary mapping category names to logits
        """
        outputs = {}

        if self.shared_encoder:
            encoded = self.encoder(x, mask)
            for cat, classifier in self.classifiers.items():
                outputs[cat] = classifier(encoded)
        else:
            for cat, model in self.models.items():
                outputs[cat] = model(x, mask)

        return outputs

    def predict_probs(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Get per-category probabilities."""
        logits = self.forward(x, mask)
        return {cat: F.softmax(log, dim=-1) for cat, log in logits.items()}

    def merge_predictions(
        self,
        category_probs: Dict[str, torch.Tensor],
        threshold: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Merge category predictions into unified landmark predictions.

        Args:
            category_probs: Dictionary of per-category probabilities
            threshold: Detection threshold

        Returns:
            Tuple of (merged_probs, predicted_classes)
            merged_probs: (batch, seq_len, 9) - probabilities for all classes
            predicted_classes: (batch, seq_len) - predicted class indices
        """
        batch_size = list(category_probs.values())[0].shape[0]
        seq_len = list(category_probs.values())[0].shape[1]
        device = list(category_probs.values())[0].device

        # Initialize merged probabilities
        # Index mapping: 0=background, 1=V, 2=G, 3=Sc, 4=Sr, 5=Fc, 6=Fr, 7=Nc, 8=Nr
        merged = torch.zeros(batch_size, seq_len, 9, device=device)

        # Map category outputs to merged indices
        # Vowel: background=0, V=1
        merged[:, :, 1] = category_probs['vowel'][:, :, 1] if category_probs['vowel'].shape[-1] > 1 else category_probs['vowel'][:, :, 0]

        # Glide: background=0, G=1
        merged[:, :, 2] = category_probs['glide'][:, :, 1] if category_probs['glide'].shape[-1] > 1 else category_probs['glide'][:, :, 0]

        # Stop: background=0, Sc=1, Sr=2
        merged[:, :, 3] = category_probs['stop'][:, :, 1]  # Sc
        merged[:, :, 4] = category_probs['stop'][:, :, 2]  # Sr

        # Fricative
        merged[:, :, 5] = category_probs['fricative'][:, :, 1]  # Fc
        merged[:, :, 6] = category_probs['fricative'][:, :, 2]  # Fr

        # Nasal
        merged[:, :, 7] = category_probs['nasal'][:, :, 1]  # Nc
        merged[:, :, 8] = category_probs['nasal'][:, :, 2]  # Nr

        # Background is complement of max landmark
        max_landmark_prob = merged[:, :, 1:].max(dim=-1)[0]
        merged[:, :, 0] = 1 - max_landmark_prob

        # Normalize
        merged = merged / (merged.sum(dim=-1, keepdim=True) + 1e-9)

        # Get predicted classes
        predicted = merged.argmax(dim=-1)

        return merged, predicted


def create_model(
    model_type: str = "single",
    feature_dim: int = 80,
    **kwargs
) -> nn.Module:
    """
    Factory function to create landmark detection model.

    Args:
        model_type: "single" for single multi-class, "per_category" for 5 models
        feature_dim: Input feature dimension
        **kwargs: Additional model arguments

    Returns:
        Landmark detection model
    """
    if model_type == "single":
        return LandmarkClassifier(input_dim=feature_dim, **kwargs)
    elif model_type == "per_category":
        # Filter out kwargs not accepted by PerCategoryModels
        per_category_kwargs = {k: v for k, v in kwargs.items() if k != 'num_classes'}
        return PerCategoryModels(input_dim=feature_dim, **per_category_kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == '__main__':
    # Test the models
    print("Testing landmark classification models...")

    batch_size = 2
    seq_len = 100
    input_dim = 80

    x = torch.randn(batch_size, seq_len, input_dim)
    mask = torch.ones(batch_size, seq_len)

    # Test single multi-class model
    print("\n1. SingleClassModel:")
    single_model = LandmarkClassifier(
        input_dim=input_dim,
        d_model=128,
        num_layers=4,
        num_heads=4,
        d_ff=512,
        num_classes=9
    )
    num_params = sum(p.numel() for p in single_model.parameters())
    print(f"   Parameters: {num_params:,}")

    logits = single_model(x, mask)
    print(f"   Output shape: {logits.shape}")

    probs = single_model.predict_probs(x, mask)
    print(f"   Probs sum: {probs[0, 0].sum().item():.4f}")

    # Test per-category models
    print("\n2. PerCategoryModels:")
    cat_model = PerCategoryModels(
        input_dim=input_dim,
        d_model=64,
        num_layers=2,
        num_heads=2,
        d_ff=256,
        shared_encoder=False
    )
    num_params = sum(p.numel() for p in cat_model.parameters())
    print(f"   Parameters: {num_params:,}")

    outputs = cat_model(x, mask)
    for cat, out in outputs.items():
        print(f"   {cat}: {out.shape}")

    # Test merging
    cat_probs = cat_model.predict_probs(x, mask)
    merged, predicted = cat_model.merge_predictions(cat_probs)
    print(f"   Merged shape: {merged.shape}")
    print(f"   Predicted shape: {predicted.shape}")

    # Test with shared encoder
    print("\n3. PerCategoryModels (shared encoder):")
    cat_model_shared = PerCategoryModels(
        input_dim=input_dim,
        d_model=128,
        num_layers=4,
        num_heads=4,
        d_ff=512,
        shared_encoder=True
    )
    num_params = sum(p.numel() for p in cat_model_shared.parameters())
    print(f"   Parameters: {num_params:,}")
