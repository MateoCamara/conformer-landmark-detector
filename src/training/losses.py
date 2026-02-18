"""
Loss functions for acoustic landmark detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class WeightedCrossEntropyLoss(nn.Module):
    """
    Weighted cross-entropy loss for imbalanced landmark detection.

    Supports both hard labels and soft labels.
    """

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        reduction: str = 'mean'
    ):
        """
        Initialize weighted cross-entropy loss.

        Args:
            class_weights: Per-class weights tensor
            label_smoothing: Label smoothing factor
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()

        self.class_weights = class_weights
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute weighted cross-entropy loss.

        Args:
            logits: Model output of shape (batch, seq_len, num_classes)
            targets: Target labels
                - Hard labels: (batch, seq_len) with class indices
                - Soft labels: (batch, seq_len, num_classes) with probabilities
            mask: Optional mask of shape (batch, seq_len), 1 for valid, 0 for padding

        Returns:
            Loss scalar
        """
        batch_size, seq_len, num_classes = logits.shape

        # Determine if soft labels
        is_soft_labels = targets.dim() == 3

        # Move weights to correct device
        if self.class_weights is not None:
            weights = self.class_weights.to(logits.device)
        else:
            weights = torch.ones(num_classes, device=logits.device)

        if is_soft_labels:
            # Soft label cross-entropy
            log_probs = F.log_softmax(logits, dim=-1)

            # Apply label smoothing to soft labels
            if self.label_smoothing > 0:
                smooth_targets = targets * (1 - self.label_smoothing) + \
                                 self.label_smoothing / num_classes
            else:
                smooth_targets = targets

            # Weighted cross-entropy
            # loss = -sum(w_c * y_c * log(p_c))
            loss = -torch.sum(weights * smooth_targets * log_probs, dim=-1)
        else:
            # Hard label cross-entropy
            # Flatten for cross_entropy
            logits_flat = logits.view(-1, num_classes)
            targets_flat = targets.view(-1)

            loss = F.cross_entropy(
                logits_flat,
                targets_flat,
                weight=weights,
                label_smoothing=self.label_smoothing,
                reduction='none'
            )
            loss = loss.view(batch_size, seq_len)

        # Apply mask
        if mask is not None:
            loss = loss * mask
            if self.reduction == 'mean':
                return loss.sum() / (mask.sum() + 1e-9)
            elif self.reduction == 'sum':
                return loss.sum()
            else:
                return loss
        else:
            if self.reduction == 'mean':
                return loss.mean()
            elif self.reduction == 'sum':
                return loss.sum()
            else:
                return loss


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    From "Focal Loss for Dense Object Detection" (Lin et al., 2017)
    """

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        """
        Initialize focal loss.

        Args:
            alpha: Per-class weights (balancing factor)
            gamma: Focusing parameter (0 = CE, higher = more focus on hard examples)
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()

        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            logits: (batch, seq_len, num_classes)
            targets: (batch, seq_len) for hard labels or (batch, seq_len, num_classes) for soft
            mask: Optional attention mask

        Returns:
            Loss scalar
        """
        batch_size, seq_len, num_classes = logits.shape

        # Get probabilities
        probs = F.softmax(logits, dim=-1)

        is_soft_labels = targets.dim() == 3

        if is_soft_labels:
            # For soft labels, use the target distribution
            # p_t is the probability at the target class weighted by soft label
            p_t = (probs * targets).sum(dim=-1)  # (batch, seq_len)

            # Focal weight
            focal_weight = (1 - p_t) ** self.gamma

            # Log probability
            log_probs = F.log_softmax(logits, dim=-1)

            # Apply alpha if provided
            if self.alpha is not None:
                alpha = self.alpha.to(logits.device)
                alpha_t = (alpha * targets).sum(dim=-1)
            else:
                alpha_t = 1.0

            # Focal loss
            loss = -alpha_t * focal_weight * (targets * log_probs).sum(dim=-1)
        else:
            # Hard labels
            # Flatten
            logits_flat = logits.view(-1, num_classes)
            targets_flat = targets.view(-1)

            # Get p_t
            probs_flat = F.softmax(logits_flat, dim=-1)
            p_t = probs_flat.gather(1, targets_flat.unsqueeze(1)).squeeze(1)

            # Focal weight
            focal_weight = (1 - p_t) ** self.gamma

            # CE loss
            ce_loss = F.cross_entropy(logits_flat, targets_flat, reduction='none')

            # Apply alpha
            if self.alpha is not None:
                alpha = self.alpha.to(logits.device)
                alpha_t = alpha.gather(0, targets_flat)
            else:
                alpha_t = 1.0

            loss = alpha_t * focal_weight * ce_loss
            loss = loss.view(batch_size, seq_len)

        # Apply mask
        if mask is not None:
            loss = loss * mask
            if self.reduction == 'mean':
                return loss.sum() / (mask.sum() + 1e-9)
            elif self.reduction == 'sum':
                return loss.sum()
            else:
                return loss
        else:
            if self.reduction == 'mean':
                return loss.mean()
            elif self.reduction == 'sum':
                return loss.sum()
            else:
                return loss


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation-like tasks.

    Good for handling class imbalance.
    """

    def __init__(
        self,
        smooth: float = 1.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute Dice loss.

        Args:
            logits: (batch, seq_len, num_classes)
            targets: (batch, seq_len, num_classes) - must be soft/one-hot
            mask: Optional mask

        Returns:
            Loss scalar
        """
        probs = F.softmax(logits, dim=-1)

        # Apply mask
        if mask is not None:
            mask = mask.unsqueeze(-1)
            probs = probs * mask
            targets = targets * mask

        # Compute Dice per class
        intersection = (probs * targets).sum(dim=(0, 1))
        union = probs.sum(dim=(0, 1)) + targets.sum(dim=(0, 1))

        dice = (2 * intersection + self.smooth) / (union + self.smooth)

        # Average over classes
        if self.reduction == 'mean':
            return 1 - dice.mean()
        elif self.reduction == 'sum':
            return (1 - dice).sum()
        else:
            return 1 - dice


class CombinedLoss(nn.Module):
    """
    Combine multiple loss functions.
    """

    def __init__(
        self,
        losses: list,
        weights: Optional[list] = None
    ):
        """
        Args:
            losses: List of loss modules
            weights: Optional list of weights for each loss
        """
        super().__init__()
        self.losses = nn.ModuleList(losses)
        self.weights = weights or [1.0] * len(losses)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        total_loss = 0
        for loss_fn, weight in zip(self.losses, self.weights):
            total_loss += weight * loss_fn(logits, targets, mask)
        return total_loss


def create_loss(
    loss_type: str = 'weighted_ce',
    class_weights: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
    **kwargs
) -> nn.Module:
    """
    Factory function to create loss module.

    Args:
        loss_type: 'weighted_ce', 'focal', 'dice', or 'combined'
        class_weights: Per-class weights
        label_smoothing: Label smoothing factor
        focal_gamma: Gamma for focal loss

    Returns:
        Loss module
    """
    if loss_type == 'weighted_ce':
        return WeightedCrossEntropyLoss(
            class_weights=class_weights,
            label_smoothing=label_smoothing
        )
    elif loss_type == 'ce':
        # Plain cross-entropy without class weights
        return WeightedCrossEntropyLoss(
            class_weights=None,
            label_smoothing=label_smoothing
        )
    elif loss_type == 'focal':
        return FocalLoss(
            alpha=class_weights,
            gamma=focal_gamma
        )
    elif loss_type == 'dice':
        return DiceLoss()
    elif loss_type == 'combined':
        # CE + Dice
        return CombinedLoss([
            WeightedCrossEntropyLoss(class_weights=class_weights, label_smoothing=label_smoothing),
            DiceLoss()
        ], weights=[0.7, 0.3])
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == '__main__':
    # Test loss functions
    print("Testing loss functions...")

    batch_size = 4
    seq_len = 100
    num_classes = 9

    logits = torch.randn(batch_size, seq_len, num_classes)
    hard_targets = torch.randint(0, num_classes, (batch_size, seq_len))
    soft_targets = F.softmax(torch.randn(batch_size, seq_len, num_classes), dim=-1)
    mask = torch.ones(batch_size, seq_len)
    mask[:, 80:] = 0  # Mask last 20 frames

    # Test weighted CE
    print("\n1. WeightedCrossEntropyLoss:")
    ce_loss = WeightedCrossEntropyLoss()
    loss_hard = ce_loss(logits, hard_targets, mask)
    loss_soft = ce_loss(logits, soft_targets, mask)
    print(f"   Hard labels: {loss_hard.item():.4f}")
    print(f"   Soft labels: {loss_soft.item():.4f}")

    # Test focal loss
    print("\n2. FocalLoss:")
    focal_loss = FocalLoss(gamma=2.0)
    loss_hard = focal_loss(logits, hard_targets, mask)
    loss_soft = focal_loss(logits, soft_targets, mask)
    print(f"   Hard labels: {loss_hard.item():.4f}")
    print(f"   Soft labels: {loss_soft.item():.4f}")

    # Test with class weights
    print("\n3. With class weights:")
    weights = torch.tensor([0.1, 1.0, 2.0, 1.5, 1.5, 2.0, 2.0, 4.0, 4.0])
    weighted_ce = WeightedCrossEntropyLoss(class_weights=weights)
    loss = weighted_ce(logits, soft_targets, mask)
    print(f"   Weighted CE: {loss.item():.4f}")
