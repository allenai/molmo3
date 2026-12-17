import torch
from torch.nn import functional as F

from olmo.config import BaseConfig
import torch.nn as nn
from olmo.torch_util import segment_mean, segment_sum


def torch_focal_loss(logits: torch.Tensor, labels: torch.Tensor, alpha, gamma) -> torch.Tensor:
    """Per-element sigmoid focal loss (Lin et al., 2017), computed in float32."""
    logits, labels = logits.float(), labels.float()
    prob    = logits.sigmoid()
    bce     = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    p_t     = prob * labels + (1 - prob) * (1 - labels)
    alpha_t = alpha * labels + (1 - alpha) * (1 - labels)
    return alpha_t * (1 - p_t) ** gamma * bce


# Compiled into fused forward/backward kernels; dynamic since the number of points varies per batch
_compiled_focal_loss = torch.compile(torch_focal_loss, dynamic=True)


def focal_loss(logits: torch.Tensor, labels: torch.Tensor, alpha, gamma) -> torch.Tensor:
    if logits.is_cuda:
        return _compiled_focal_loss(logits, labels, alpha, gamma)
    return torch_focal_loss(logits, labels, alpha, gamma)


class SegmentationLossConfig(BaseConfig):
    # Sam3 uses 200:10, but its not clear how scale that so it is relative-ish to
    # cross entropy loss so we use 20:1
    focal_weight: float = 20
    dice_weight: float = 1
    # Sam3 defaults
    alpha: float = 0.25
    gamma: float = 2.0
    eps: float = 1.0

    def build(self, summed=True):
        return SegmentationLossSum(self)


class SegmentationLossSum(nn.Module):
    def __init__(self, config: SegmentationLossConfig):
        super().__init__()
        self.config = config

    def __call__(self, logits, labels, counts, weights):
        if logits.shape[0] == 0:
            z = torch.zeros((), device=logits.device, dtype=torch.float32)
            return logits.sum(), {
                "loss_focal": (z, 0),
                "loss_dice":  (z, 0),
                "segmentation_iou": (z, 0)
            }
        l_focal = focal_loss(logits, labels, self.config.alpha, self.config.gamma)
        l_focal = segment_mean(l_focal.float(), counts, unsafe=False)
        if weights is None:
            l_focal = l_focal.sum()
            n = counts.shape[0]
        else:
            l_focal = torch.dot(l_focal, weights)
            n = weights.sum()

        if self.config.dice_weight == 0:
            return self.config.focal_weight * l_focal, {
                "loss_focal": (l_focal, n),
            }

        dice, iou = self._dice_and_iou(logits, labels, counts)
        if weights is None:
            l_dice = (1.0 - dice).sum()
            dice = dice.sum()
            iou = iou.sum()
        else:
            l_dice = torch.dot(1.0 - dice, weights)
            dice = torch.dot(dice, weights)
            iou = torch.dot(iou, weights)

        total = self.config.focal_weight * l_focal + self.config.dice_weight * l_dice
        return total, {
            "loss_focal": (l_focal, n),
            "loss_dice":  (l_dice, n),
            "segmentation_iou": (iou, n),
        }

    def _dice_and_iou(
        self,
        logits: torch.Tensor,
        flat_labels: torch.Tensor,
        counts,
    ) -> torch.Tensor:
        cfg  = self.config
        prob = logits.sigmoid()
        parts = torch.stack([prob * flat_labels, prob + flat_labels], dim=1)
        buckets = segment_sum(parts.float(), counts, unsafe=False)
        dice_score = (2.0 * buckets[:, 0] + cfg.eps) / (buckets[:, 1] + cfg.eps)
        iou_score = (buckets[:, 0] + cfg.eps) / (buckets[:, 1] - buckets[:, 0] + cfg.eps)
        return dice_score, iou_score
