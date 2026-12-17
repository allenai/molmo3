import torch
import torch.nn.functional as F
from packaging import version
from torch import nn

from olmo.config import BaseConfig
from olmo.tokenizer import ANY_NUMERIC_TOKEN


class CrossEntropyLossConfig(BaseConfig):
    fused_loss: bool = False
    """
    Whether to use the fused CE loss function from `flash-attn`.
    """

    compile: bool = True
    """
    Whether to compile the loss function
    """

    z_loss: float = 1e-4
    """
    The scale of the auxiliary loss function (z-loss).
    """

    float32_logits: bool = True

    def build_loss_fn(self, dynamic=True):
        if self.fused_loss:
            import flash_attn
            from flash_attn.ops.triton.cross_entropy import (  # type: ignore
                cross_entropy_loss,
            )
            ce_loss_use_ignore_index_param = version.parse(flash_attn.__version__) >= version.parse("2.5.8")

            def _loss(logits, labels, weights=None, ignore_index=None, reduction: str="sum"):
                if self.float32_logits:
                    logits = logits.float()
                if ce_loss_use_ignore_index_param:
                    ignore_index_kwarg = {"ignore_index": ignore_index}
                else:
                    ignore_index_kwarg = {"ignored_index": ignore_index}
                assert reduction in ("sum", "none")

                loss, z_loss = cross_entropy_loss(
                    logits,
                    labels,
                    label_smoothing=0.0,
                    logit_scale=1.0,
                    lse_square_scale=self.z_loss,
                    inplace_backward=False,
                    process_group=None,
                    **ignore_index_kwarg,
                )

                if reduction == "sum":
                    if weights is None:
                        loss = loss.sum()
                    else:
                        loss = torch.dot(loss, weights)
                elif weights is not None:
                    loss = loss * weights

                if not self.z_loss:
                    return loss, None

                if reduction == "sum":
                    if weights is None:
                        z_loss = z_loss.sum()
                    else:
                        z_loss = torch.dot(z_loss, weights)
                elif weights is not None:
                    z_loss = z_loss * weights
                return loss, z_loss * self.z_loss
        else:
            def _loss(logits, labels, weights=None, ignore_index=-100, reduction: str="sum"):
                if self.float32_logits:
                    logits = logits.float()
                assert reduction in ("sum", "none")
                _reduc = "none" if weights is not None else reduction
                logits = logits.view(-1, logits.size(-1))
                labels = labels.view(-1)
                loss = F.cross_entropy(logits, labels, ignore_index=ignore_index, reduction=_reduc)

                if weights is not None:
                    if reduction == "sum":
                        loss = torch.dot(loss, weights.view(-1))
                    else:
                        loss = loss * weights

                if not self.z_loss:
                    return loss, None

                if weights is None:
                    z_weights = (labels != ignore_index)
                else:
                    z_weights = (labels != ignore_index) * weights.view(-1)
                z_squared = logits.logsumexp(-1).pow(2)
                if reduction == "sum":
                    z_loss = torch.dot(z_squared, z_weights) * self.z_loss
                elif reduction == "none":
                    z_loss = z_squared * z_weights * self.z_loss
                else:
                    raise NotImplementedError(f"Invalid reduction: {reduction}")
                return loss, z_loss
        if self.compile:
            _loss = torch.compile(_loss, dynamic=dynamic)
        return _loss

    def build(self):
        return MolmoCrossEntropyLoss(self)


class MolmoCrossEntropyLoss(nn.Module):
    def __init__(self, cfg: CrossEntropyLossConfig):
        super().__init__()
        self.cfg = cfg
        self._loss_fn = cfg.build_loss_fn(False)
        self._loss_fn_dynamic = cfg.build_loss_fn(dynamic=True)

    def forward(self, logits, labels, loss_masks, response_logits_only=False, numeric_mask=None):
        """`numeric_mask` is a [vocab] bool mask; if set, `ANY_NUMERIC_TOKEN` labels are trained with
        the summed probability of the tokens in it"""
        metrics = {}
        if labels is not None:
            if response_logits_only:
                response_mask = loss_masks > 0
                labels = labels.view(-1)[response_mask.view(-1)]
                loss_masks = loss_masks.view(-1)[response_mask.view(-1)]
                ignore_index = -100
            else:
                logits = logits.view(-1, logits.size(-1))
                labels = labels.view(-1)
                ignore_index = -1
            if numeric_mask is not None:
                is_numeric = labels == ANY_NUMERIC_TOKEN
                ce_labels = torch.where(is_numeric, ignore_index, labels)
            else:
                ce_labels = labels
            if response_logits_only:
                ce_loss, z_loss = self._loss_fn_dynamic(logits, ce_labels, loss_masks)
            else:
                ce_loss, z_loss = self._loss_fn(logits, ce_labels, loss_masks, ignore_index=-1)
            acc = torch.argmax(logits, -1) == labels
            if numeric_mask is not None:
                numeric_logits = logits[is_numeric].float()
                numeric_weights = loss_masks.view(-1)[is_numeric].float()
                lse = numeric_logits.logsumexp(-1)
                group_lse = numeric_logits.masked_fill(~numeric_mask[None, :], float("-inf")).logsumexp(-1)
                ce_loss = ce_loss + torch.dot(lse - group_lse, numeric_weights)
                if z_loss is not None:
                    z_loss = z_loss + torch.dot(lse.pow(2), numeric_weights) * self.cfg.z_loss
                acc[is_numeric] = numeric_mask[numeric_logits.argmax(-1)]
            weight = loss_masks.sum()
            metrics["CrossEntropyLoss"] = (ce_loss, weight)
            metrics["Accuracy"] = torch.dot(acc.float(), loss_masks.view(-1).float()), weight
            if z_loss is not None:
                metrics["ZLoss"] = (ce_loss, weight)
                loss = ce_loss + z_loss
            else:
                loss = ce_loss
        else:
            loss = None
        return loss, metrics




