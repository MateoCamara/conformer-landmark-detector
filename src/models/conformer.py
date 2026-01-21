"""
Conformer encoder for acoustic landmark detection.

Based on "Conformer: Convolution-augmented Transformer for Speech Recognition"
(Gulati et al., 2020)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class RelativePositionalEncoding(nn.Module):
    """Relative positional encoding for attention."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        # Create relative position embeddings
        pe = torch.zeros(2 * max_len - 1, d_model)
        position = torch.arange(0, 2 * max_len - 1, dtype=torch.float).unsqueeze(1)
        position = position - max_len + 1

        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, length: int) -> torch.Tensor:
        """Get relative positional encoding for given sequence length."""
        center = self.max_len - 1
        return self.pe[center - length + 1:center + length]


class Swish(nn.Module):
    """Swish activation function."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class GLU(nn.Module):
    """Gated Linear Unit."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs, gate = x.chunk(2, dim=self.dim)
        return outputs * torch.sigmoid(gate)


class FeedForwardModule(nn.Module):
    """Feed-forward module in Conformer."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        super().__init__()

        self.layer_norm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = Swish()
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention module."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1
    ):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.layer_norm = nn.LayerNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask of shape (batch, seq_len)
        """
        batch_size, seq_len, _ = x.shape

        # Layer norm
        x = self.layer_norm(x)

        # Linear projections
        q = self.w_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # Attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Apply mask if provided
        if mask is not None:
            # Expand mask for multi-head attention
            mask = mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, seq_len)
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # Softmax and dropout
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        context = torch.matmul(attn_weights, v)

        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # Output projection
        output = self.w_o(context)
        output = self.dropout(output)

        return output


class ConvolutionModule(nn.Module):
    """Convolution module in Conformer."""

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 31,
        dropout: float = 0.1
    ):
        super().__init__()

        assert kernel_size % 2 == 1, "Kernel size must be odd"

        self.layer_norm = nn.LayerNorm(d_model)

        # Pointwise conv (expand)
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = GLU(dim=1)

        # Depthwise conv
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.activation = Swish()

        # Pointwise conv (project)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
        """
        x = self.layer_norm(x)

        # Transpose for conv: (batch, d_model, seq_len)
        x = x.transpose(1, 2)

        # Pointwise conv + GLU
        x = self.pointwise_conv1(x)
        x = self.glu(x)

        # Depthwise conv
        x = self.depthwise_conv(x)
        x = self.batch_norm(x)
        x = self.activation(x)

        # Pointwise conv
        x = self.pointwise_conv2(x)
        x = self.dropout(x)

        # Transpose back: (batch, seq_len, d_model)
        x = x.transpose(1, 2)

        return x


class ConformerBlock(nn.Module):
    """Single Conformer block."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        attention_dropout: float = 0.1
    ):
        super().__init__()

        # Feed-forward module (first half)
        self.ff1 = FeedForwardModule(d_model, d_ff, dropout)

        # Multi-head self-attention
        self.mhsa = MultiHeadSelfAttention(d_model, num_heads, attention_dropout)

        # Convolution module
        self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout)

        # Feed-forward module (second half)
        self.ff2 = FeedForwardModule(d_model, d_ff, dropout)

        # Final layer norm
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional attention mask
        """
        # First FF (with 0.5 residual)
        x = x + 0.5 * self.ff1(x)

        # MHSA
        x = x + self.mhsa(x, mask)

        # Convolution
        x = x + self.conv(x)

        # Second FF (with 0.5 residual)
        x = x + 0.5 * self.ff2(x)

        # Final layer norm
        x = self.layer_norm(x)

        return x


class ConformerEncoder(nn.Module):
    """
    Conformer encoder for acoustic landmark detection.

    Takes mel-spectrogram or other features as input and produces
    contextualized representations.
    """

    def __init__(
        self,
        input_dim: int = 80,
        d_model: int = 256,
        num_layers: int = 12,
        num_heads: int = 4,
        d_ff: int = 1024,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        max_len: int = 5000
    ):
        """
        Initialize Conformer encoder.

        Args:
            input_dim: Input feature dimension
            d_model: Model dimension
            num_layers: Number of Conformer blocks
            num_heads: Number of attention heads
            d_ff: Feed-forward dimension
            conv_kernel_size: Kernel size for convolution module
            dropout: Dropout rate
            attention_dropout: Attention dropout rate
            max_len: Maximum sequence length
        """
        super().__init__()

        self.input_dim = input_dim
        self.d_model = d_model

        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)

        # Conformer blocks
        self.layers = nn.ModuleList([
            ConformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                conv_kernel_size=conv_kernel_size,
                dropout=dropout,
                attention_dropout=attention_dropout
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, input_dim)
            mask: Optional attention mask of shape (batch, seq_len)

        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        # Input projection
        x = self.input_proj(x)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Pass through Conformer blocks
        for layer in self.layers:
            x = layer(x, mask)

        return x


class LandmarkDetectionHead(nn.Module):
    """Classification head for landmark detection."""

    def __init__(
        self,
        d_model: int,
        num_classes: int = 9,
        dropout: float = 0.3
    ):
        """
        Initialize detection head.

        Args:
            d_model: Input dimension from encoder
            num_classes: Number of output classes (including background)
            dropout: Dropout rate before classifier
        """
        super().__init__()

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Encoder output of shape (batch, seq_len, d_model)

        Returns:
            Logits of shape (batch, seq_len, num_classes)
        """
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits


class ConformerLandmarkDetector(nn.Module):
    """
    Complete Conformer-based landmark detector.

    Combines encoder and detection head.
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
        super().__init__()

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

        self.head = LandmarkDetectionHead(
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
        logits = self.head(encoded)
        return logits

    def predict(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get probabilities instead of logits."""
        logits = self.forward(x, mask)
        return F.softmax(logits, dim=-1)


if __name__ == '__main__':
    # Test the model
    print("Testing ConformerLandmarkDetector...")

    model = ConformerLandmarkDetector(
        input_dim=80,
        d_model=256,
        num_layers=4,  # Smaller for testing
        num_heads=4,
        d_ff=1024,
        num_classes=9
    )

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {num_params:,}")

    # Test forward pass
    batch_size = 4
    seq_len = 100
    input_dim = 80

    x = torch.randn(batch_size, seq_len, input_dim)
    mask = torch.ones(batch_size, seq_len)

    print(f"\nInput shape: {x.shape}")

    logits = model(x, mask)
    print(f"Output shape: {logits.shape}")

    probs = model.predict(x, mask)
    print(f"Probs shape: {probs.shape}")
    print(f"Probs sum (should be ~1): {probs[0, 0].sum().item():.4f}")
