"""
Loss utilities for diffusion and segmentation.
- Diffusion helpers (KL, normal CDF, discretized Gaussian log-likelihood)
- Segmentation losses (Dice, Focal, Tversky, Boundary, GeneralizedDice)
- Combiners and factories (CombinedLoss, LossFactory, create_loss_function)
"""

import numpy as np
import torch as th
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List

def normal_kl(mean1, logvar1, mean2, logvar2):
    """
    Compute the KL divergence between two gaussians.

    """
    tensor = None
    for obj in (mean1, logvar1, mean2, logvar2):
        if isinstance(obj, th.Tensor):
            tensor = obj
            break
    assert tensor is not None, "at least one argument must be a Tensor"

    # Force variances to be Tensors. Broadcasting helps convert scalars to
    # Tensors, but it does not work for th.exp().
    logvar1, logvar2 = [
        x if isinstance(x, th.Tensor) else th.tensor(x).to(tensor)
        for x in (logvar1, logvar2)
    ]

    return 0.5 * (
        -1.0
        + logvar2
        - logvar1
        + th.exp(logvar1 - logvar2)
        + ((mean1 - mean2) ** 2) * th.exp(-logvar2)
    )


def approx_standard_normal_cdf(x):
    """
    A fast approximation of the cumulative distribution function of the
    standard normal.
    """
    return 0.5 * (1.0 + th.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * th.pow(x, 3))))


def discretized_gaussian_log_likelihood(x, *, means, log_scales):
    """
    Compute the log-likelihood of a Gaussian distribution discretizing to a
    given image.

    :param x: the target images. It is assumed that this was uint8 values,
              rescaled to the range [-1, 1].
    :param means: the Gaussian mean Tensor.
    :param log_scales: the Gaussian log stddev Tensor.
    :return: a tensor like x of log probabilities (in nats).
    """
    assert x.shape == means.shape == log_scales.shape
    centered_x = x - means
    inv_stdv = th.exp(-log_scales)
    plus_in = inv_stdv * (centered_x + 1.0 / 255.0)
    cdf_plus = approx_standard_normal_cdf(plus_in)
    min_in = inv_stdv * (centered_x - 1.0 / 255.0)
    cdf_min = approx_standard_normal_cdf(min_in)
    log_cdf_plus = th.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = th.log((1.0 - cdf_min).clamp(min=1e-12))
    cdf_delta = cdf_plus - cdf_min
    log_probs = th.where(
        x < -0.999,
        log_cdf_plus,
        th.where(x > 0.999, log_one_minus_cdf_min, th.log(cdf_delta.clamp(min=1e-12))),
    )
    assert log_probs.shape == x.shape
    return log_probs

# --- Segmentation losses merged from top-level losses.py ---
class DiceLoss(nn.Module):
    """Dice loss for multi-class or multi-label segmentation.
    Options:
    - include_background: include channel 0 in computation
    - to_onehot_y: convert integer labels to one-hot
    - sigmoid/softmax: activation on logits
    - squared_pred/jaccard: variants for numerator/denominator
    """

    def __init__(
        self,
        include_background: bool = False,
        to_onehot_y: bool = True,
        sigmoid: bool = False,
        softmax: bool = True,
        squared_pred: bool = False,
        jaccard: bool = False,
        smooth_nr: float = 1e-5,
        smooth_dr: float = 1e-5,
    ):
        super().__init__()
        self.include_background = include_background
        self.to_onehot_y = to_onehot_y
        self.sigmoid = sigmoid
        self.softmax = softmax
        self.squared_pred = squared_pred
        self.jaccard = jaccard
        self.smooth_nr = smooth_nr
        self.smooth_dr = smooth_dr

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.sigmoid:
            pred = torch.sigmoid(pred)
        elif self.softmax:
            pred = F.softmax(pred, dim=1)
        if self.to_onehot_y:
            target = F.one_hot(target.long(), num_classes=pred.shape[1])
            target = target.permute(0, 4, 1, 2, 3).float()
        if not self.include_background:
            pred = pred[:, 1:]
            target = target[:, 1:]
        intersection = torch.sum(pred * target, dim=(2, 3, 4))
        if self.squared_pred:
            pred_sum = torch.sum(pred * pred, dim=(2, 3, 4))
        else:
            pred_sum = torch.sum(pred, dim=(2, 3, 4))
        target_sum = torch.sum(target, dim=(2, 3, 4))
        if self.jaccard:
            union = pred_sum + target_sum - intersection
            score = (intersection + self.smooth_nr) / (union + self.smooth_dr)
        else:
            score = (2.0 * intersection + self.smooth_nr) / (pred_sum + target_sum + self.smooth_dr)
        return 1.0 - score.mean()

class FocalLoss(nn.Module):
    """Focal loss to address class imbalance.
    alpha: per-class weights
    gamma: focusing parameter
    ignore_index: label value to ignore
    """

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0, ignore_index: int = -100):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(pred, target.long(), weight=self.alpha, ignore_index=self.ignore_index, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

class TverskyLoss(nn.Module):
    """Tversky loss with tunable FP/FN penalties (alpha/beta)."""

    def __init__(self, alpha: float = 0.5, beta: float = 0.5, smooth: float = 1e-5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = F.softmax(pred, dim=1)
        target = F.one_hot(target.long(), num_classes=pred.shape[1])
        target = target.permute(0, 4, 1, 2, 3).float()
        TP = (pred * target).sum(dim=(2, 3, 4))
        FP = ((1 - target) * pred).sum(dim=(2, 3, 4))
        FN = (target * (1 - pred)).sum(dim=(2, 3, 4))
        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        return 1 - tversky.mean()

class BoundaryLoss(nn.Module):
    """Boundary-aware loss using distance transform weighting near edges."""

    def __init__(self, theta0: float = 3, theta: float = 5):
        super().__init__()
        self.theta0 = theta0
        self.theta = theta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = F.softmax(pred, dim=1)
        dist_maps = self._compute_distance_maps(target)
        loss = pred.new_tensor(0.0)
        for i in range(1, pred.shape[1]):
            pred_i = pred[:, i]
            dist_i = dist_maps[:, i]
            weights = torch.exp(-dist_i / self.theta)
            loss = loss + (weights * pred_i).sum() / (weights.sum() + 1e-8)
        return loss / max(1, (pred.shape[1] - 1))

    def _compute_distance_maps(self, target: torch.Tensor) -> torch.Tensor:
        from scipy.ndimage import distance_transform_edt
        batch_size, h, w, d = target.shape
        num_classes = int(target.max().item()) + 1
        dist_maps = torch.zeros(batch_size, num_classes, h, w, d, device=target.device, dtype=torch.float32)
        for b in range(batch_size):
            for c in range(1, num_classes):
                mask = (target[b] == c).cpu().numpy()
                if mask.sum() > 0:
                    dist = distance_transform_edt(1 - mask)
                    dist_maps[b, c] = torch.from_numpy(dist).to(target.device)
        return dist_maps

class GeneralizedDiceLoss(nn.Module):
    """Generalized Dice loss with per-class inverse-volume weights."""

    def __init__(self, include_background: bool = False, smooth: float = 1e-5, eps: float = 1e-8):
        super().__init__()
        self.include_background = include_background
        self.smooth = smooth
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.dim() != 5:
            raise ValueError("GeneralizedDiceLoss expects pred with shape (B,C,H,W,D)")
        pred = F.softmax(pred, dim=1)
        num_classes = pred.shape[1]
        if target.dim() == 5:
            target = target.squeeze(1)
        target_oh = F.one_hot(target.long().clamp(min=0, max=num_classes-1), num_classes=num_classes)
        target_oh = target_oh.permute(0, 4, 1, 2, 3).float()
        start_c = 0 if self.include_background else 1
        pred_f = pred[:, start_c:]
        targ_f = target_oh[:, start_c:]
        targ_sum = targ_f.sum(dim=(0, 2, 3, 4))
        pred_sum = pred_f.sum(dim=(0, 2, 3, 4))
        inter = (pred_f * targ_f).sum(dim=(0, 2, 3, 4))
        weights = 1.0 / (targ_sum * targ_sum + self.eps)
        absent_mask = (targ_sum <= 0)
        weights = torch.where(absent_mask, torch.zeros_like(weights), weights)
        numerator = (2.0 * inter + self.smooth) * weights
        denominator = (pred_sum + targ_sum + self.smooth) * weights
        num = numerator.sum()
        den = denominator.sum() + self.eps
        loss = 1.0 - num / den
        return loss

class CombinedLoss(nn.Module):
    """Weighted sum of component losses with names for logging."""

    def __init__(self, losses: List[nn.Module], weights: List[float], names: Optional[List[str]] = None):
        super().__init__()
        assert len(losses) == len(weights), "Losses and weights must have same length"
        self.losses = nn.ModuleList(losses)
        self.weights = weights
        self.names = names or [f"loss_{i}" for i in range(len(losses))]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total_loss = torch.zeros((), device=pred.device, dtype=pred.dtype)
        loss_dict = {}
        for loss_fn, weight, name in zip(self.losses, self.weights, self.names):
            lv = loss_fn(pred, target)
            total_loss = total_loss + (float(weight) * lv)
            loss_dict[name] = lv.item()
        self.last_loss_dict = loss_dict
        return total_loss

def create_loss_function(loss_config: dict, device: torch.device) -> nn.Module:
    """Factory compatible with existing config style.
    loss_config keys:
      - type: one of {'dice','focal','tversky','boundary','weighted_ce','generalized_dice','combined'}
      - params: dict of constructor args
      - weights (for combined): list of floats
    """
    loss_type = loss_config.get('type', 'combined')
    if loss_type == 'dice':
        return DiceLoss(**loss_config.get('params', {}))
    elif loss_type == 'focal':
        params = loss_config.get('params', {})
        alpha = params.get('alpha', None)
        if alpha is not None:
            alpha = torch.tensor(alpha, device=device)
            params['alpha'] = alpha
        return FocalLoss(**params)
    elif loss_type == 'tversky':
        return TverskyLoss(**loss_config.get('params', {}))
    elif loss_type == 'boundary':
        return BoundaryLoss(**loss_config.get('params', {}))
    elif loss_type == 'weighted_ce':
        params = loss_config.get('params', {})
        class_weights = params.get('class_weights', None)
        if class_weights is not None:
            class_weights = torch.tensor(class_weights, device=device)
        return nn.CrossEntropyLoss(weight=class_weights)
    elif loss_type == 'generalized_dice':
        return GeneralizedDiceLoss(**loss_config.get('params', {}))
    elif loss_type == 'combined':
        dice_loss = DiceLoss(include_background=False, softmax=True)
        ce_loss = nn.CrossEntropyLoss()
        losses = [dice_loss, ce_loss]
        weights = loss_config.get('weights', [0.5, 0.5])
        names = ['dice', 'cross_entropy']
        return CombinedLoss(losses, weights, names)
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")

class LossFactory:
    """Convenience factory supporting common segmentation loss types and combos."""

    @staticmethod
    def create_loss(loss_type: str = 'combined', num_classes: int = 6, weights: List[float] = None, **kwargs):
        if loss_type == 'dice':
            return DiceLoss(**kwargs.get('dice_params', {}))
        elif loss_type == 'generalized_dice':
            return GeneralizedDiceLoss(**kwargs.get('dice_params', {}))
        elif loss_type == 'focal':
            focal_params = kwargs.get('focal_params', {})
            alpha = focal_params.get('alpha')
            if alpha is not None and isinstance(alpha, list):
                alpha = torch.tensor(alpha, dtype=torch.float32)
            return FocalLoss(alpha=alpha, gamma=focal_params.get('gamma', 2.0))
        elif loss_type == 'tversky':
            return TverskyLoss(**kwargs.get('tversky_params', {}))
        elif loss_type == 'boundary':
            return BoundaryLoss(**kwargs.get('boundary_params', {}))
        elif loss_type == 'cross_entropy':
            ce_w = kwargs.get('ce_class_weights', None)
            if ce_w is not None and isinstance(ce_w, list):
                ce_w = torch.tensor(ce_w, dtype=torch.float32)
            return nn.CrossEntropyLoss(weight=ce_w)
        elif loss_type == 'combined':
            dice_variant = kwargs.get('dice_variant', 'standard')
            use_focal = kwargs.get('use_focal', True)
            dice_params = kwargs.get('dice_params', {})
            if dice_variant == 'generalized':
                dice_loss = GeneralizedDiceLoss(**dice_params)
            else:
                dice_loss = DiceLoss(**dice_params)
            if use_focal:
                focal_params = kwargs.get('focal_params', {})
                alpha = focal_params.get('alpha')
                if alpha is not None and isinstance(alpha, list):
                    alpha = torch.tensor(alpha, dtype=torch.float32)
                ce_component = FocalLoss(alpha=alpha, gamma=focal_params.get('gamma', 2.0))
                ce_name = 'focal'
            else:
                ce_w = kwargs.get('ce_class_weights', None)
                if ce_w is not None and isinstance(ce_w, list):
                    ce_w = torch.tensor(ce_w, dtype=torch.float32)
                ce_component = nn.CrossEntropyLoss(weight=ce_w)
                ce_name = 'cross_entropy'
            losses = [dice_loss, ce_component]
            weights = weights or [0.6, 0.4]
            names = ['dice', ce_name]
            return CombinedLoss(losses, weights, names)
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

def calculate_class_weights(dataset, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights from dataset labels.
    Returns a tensor of shape (num_classes,).
    """
    class_counts = torch.zeros(num_classes)
    for i in range(len(dataset)):
        _, label = dataset[i]
        unique, counts = torch.unique(label.long(), return_counts=True)
        for cls, count in zip(unique, counts):
            if 0 <= cls < num_classes:
                class_counts[cls] += count
    total_samples = class_counts.sum()
    class_weights = total_samples / (num_classes * class_counts)
    class_weights[class_counts == 0] = 0
    return class_weights

