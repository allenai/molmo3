"""Referring-expression segmentation metrics (RefCOCO, gRefCOCO)"""
import numpy as np
import torch

from olmo.dist_util import get_default_device
from olmo.eval.predictions_evaluator import PredictionsEvaluator, global_mean_dict
from olmo.message import Segmentation
from olmo.util import ann_to_mask


class RefExpSegmentationEval(PredictionsEvaluator):
    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        ious = []
        total_intersection = 0
        total_union = 0
        # GRES N-acc/T-acc counts; "empty" is by pixel area since models may abstain with a blank mask
        n_correct, n_total, t_correct, t_total = 0, 0, 0, 0
        # GRES-convention cIoU/gIoU: false-positive area on no-target counts, blank mask is a correct abstention
        gres_i, gres_u, gres_iou_sum = 0, 0, 0.0
        for message, metadata in zip(predictions["messages"], metadatas):
            w, h = metadata["image_size"]
            pred = [x for x in message.multi_modal if isinstance(x, Segmentation)]
            if pred:
                pred = np.concatenate([x.masks for x in pred], 0)
            else:
                pred = np.zeros([0, h, w], dtype=np.bool_)
            if "segmentation" in metadata:
                gt = ann_to_mask(metadata["segmentation"], metadata["image_size"])
                gt = gt[None, :, :]
            else:
                gt = [ann_to_mask(x, metadata["image_size"]) for x in metadata["segmentations"]]
                if gt:
                    gt = np.stack(gt, axis=0)
                else:
                    gt = np.zeros([0, h, w], dtype=np.bool_)

            pred_union = pred.any(0) if len(pred) else np.zeros([h, w], dtype=np.bool_)
            gt_union = gt.any(0) if len(gt) else np.zeros([h, w], dtype=np.bool_)
            pred_empty = not pred_union.any()
            inter = np.logical_and(pred_union, gt_union).sum()
            uni = np.logical_or(pred_union, gt_union).sum()
            gres_i += inter
            gres_u += uni
            if gt_union.any():
                t_total += 1
                t_correct += not pred_empty
                gres_iou_sum += inter / uni
            else:
                n_total += 1
                n_correct += pred_empty
                gres_iou_sum += float(pred_empty)

            if len(pred) == 0 or len(gt) == 0:
                if len(gt) == len(pred):
                    ious.append(1.0)
                else:
                    ious.append(0)
                total_union += gt.sum()
            else:
                pred = np.any(pred, 0)
                gt = np.any(gt, 0)
                intersection = np.logical_and(pred, gt).sum()
                union = np.logical_or(pred, gt).sum()
                if union == 0:
                    iou = 1.0 if intersection == 0 else 0.0
                else:
                    iou = intersection / union
                ious.append(iou)
                total_union += union
                total_intersection += intersection
        ious = np.array(ious)
        metrics = dict(mean_iou=ious)
        for t in (0.5, 0.7):
            metrics[f"acc@{t}"] = ious >= t
        metrics = global_mean_dict(metrics)

        totals = torch.as_tensor(np.array(
            [total_intersection, total_union, n_correct, n_total, t_correct, t_total,
             gres_i, gres_u, gres_iou_sum], dtype=np.float64),
            device=get_default_device())
        torch.distributed.all_reduce(totals)
        metrics["overall_iou"] = (totals[0] / totals[1]).item()
        if totals[3] > 0:
            # Only for sets with no-target expressions (gRefCOCO); on target-only sets these equal the above
            metrics["n_acc"] = (totals[2] / totals[3]).item()
            metrics["t_acc"] = (totals[4] / totals[5]).item() if totals[5] > 0 else 0.0
            metrics["gres_ciou"] = (totals[6] / totals[7]).item()
            metrics["gres_giou"] = (totals[8] / (totals[3] + totals[5])).item()
        return metrics
