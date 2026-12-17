"""Class to build metrics for a model based on the loss"""
import logging
from dataclasses import dataclass
from dataclasses import field
from itertools import islice
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm

from olmo.config import BaseConfig, D
from olmo.data.data_loader import DataLoaderConfig
from olmo.eval.save_eval_data_config import SaveEvalDataConfig
from olmo.models.molmo.molmo import MolmoConfig
from olmo.nn.cross_entropy_loss import CrossEntropyLossConfig
from olmo.torch_util import move_to_device, get_world_size

__all__ = ["LossMetrics", "LossEvaluator", "LossEvaluatorConfig"]

log = logging.getLogger(__name__)


class LossMetrics:
    """Aggregates loss metrics from a forward pass"""

    def __init__(self, device):
        self.device = device
        self.eval_metrics = dict(
            CrossEntropyLoss=self._init_weighted_mean(),
            ZLoss=self._init_weighted_mean(),
            Accuracy=self._init_weighted_mean(),
        )
        self.reset()

    def _init_weighted_mean(self):
        return torch.zeros(2, dtype=torch.float32, device=self.device)

    def _update_weighted_mean(self, mean, total, weight):
        mean[0] += total
        mean[1] += weight

    def reset(self) -> None:
        for k, v in self.eval_metrics.items():
            v.zero_()

    def compute(self) -> Dict[str, Any]:
        metrics = {}
        if not dist.is_initialized():
            for k, v in self.eval_metrics.items():
                total, weight = v[0].item(), v[1].item()
                if weight > 0:
                    metrics[k] = total/weight
            return metrics

        # We need to ensure all ranks process the same metrics in the same order
        all_metric_names = sorted(self.eval_metrics.keys())

        for k in all_metric_names:
            values = self.eval_metrics[k].clone()
            dist.all_reduce(values, op=dist.ReduceOp.SUM)
            total, weight = values[0].item(), values[1].item()
            if weight > 0:
                metrics[k] = total/weight
        return metrics

    def update(
        self,
        batch: Dict[str, torch.Tensor],
        model_out,
    ) -> None:
        labels = batch["labels"]
        pred = torch.argmax(model_out.logits, dim=-1)
        loss_masks = batch["loss_masks"]
        if model_out.metrics is not None and "Accuracy" not in model_out.metrics:
            # FIXME it would be nice to remove this special case as well
            if len(pred.shape) == 2:
                total_weight = loss_masks.sum()
                accuracy = ((pred.flatten() == labels.flatten()).float() * loss_masks.flatten()).sum().item()
            else:
                loss_masks = loss_masks.view(-1)
                valid = loss_masks > 0
                loss_masks = loss_masks[valid]
                total_weight = loss_masks.sum()
                accuracy = ((pred == labels.flatten()[valid]).float() * loss_masks).sum().item()
            self._update_weighted_mean(self.eval_metrics["Accuracy"], accuracy, total_weight)

        if model_out.metrics is not None:
            for name, val in model_out.metrics.items():
                if name not in self.eval_metrics:
                    self.eval_metrics[name] = self._init_weighted_mean()
                try:
                    if isinstance(val, tuple):
                        self._update_weighted_mean(self.eval_metrics[name], val[0], val[1])
                    else:
                        self._update_weighted_mean(self.eval_metrics[name], val, 1)
                except Exception as e:
                    e.add_note(f"Error processing metric {name}")
                    raise e


@dataclass
class LossEvaluator:
    """Evaluates a model on a dataset based on its loss and other forward-pass metrics"""
    label: str
    eval_loader: DataLoader
    evaluator: LossMetrics
    num_batches: Optional[int] = None
    console_log_interval: Optional[int] = None
    z_loss: Optional[float] = None
    save_data: Optional[SaveEvalDataConfig] = None
    response_logits_only: bool = True

    def run(
            self, 
            model, 
            device, 
            autocast_precision, 
            loss_fn=None,
            pbar=False, 
            logger=None,
            ):
        if loss_fn is None:
            loss_fn = CrossEntropyLossConfig(z_loss=self.z_loss).build_loss_fn(self.response_logits_only)

        # Initialize data loader iterator.
        eval_batches = iter(self.eval_loader)

        # Adjust how many batches to evaluate on.
        num_eval_batches = self.num_batches
        if num_eval_batches > 0:
            try:
                num_eval_batches = min(num_eval_batches, len(self.eval_loader))
            except TypeError:
                # No defined length
                pass
            eval_batches = islice(eval_batches, num_eval_batches)

        # Run model over batches.
        viz_data = []
        with torch.inference_mode():
            self.evaluator.reset()

            for eval_step, batch in enumerate(tqdm(eval_batches, total=num_eval_batches, disable=not pbar)):
                if logger and eval_step % logger.log_interval == 0:
                    logger.log_evaluation(self.label, eval_step, num_eval_batches)
                batch = move_to_device(batch, device)
                with torch.autocast("cuda", enabled=True, dtype=autocast_precision):
                    model_out = model(
                        **batch,
                        response_logits_only=self.response_logits_only
                    )
                if model_out.loss is None:
                    loss_masks = batch["loss_masks"]
                    labels = batch["labels"]
                    if self.response_logits_only:
                        response_mask = (loss_masks > 0).view(-1)
                        loss_masks = loss_masks.view(-1)[response_mask]
                        labels = labels.view(-1)[response_mask]
                    else:
                        labels = torch.where(loss_masks > 0, labels, -1)
                    ce_loss, z_loss = loss_fn(
                        model_out.logits,
                        labels,
                        loss_masks,
                        ignore_index=-1,
                        reduction="sum",
                    )
                    total_weight = loss_masks.sum()
                    if z_loss is None:
                        model_out.loss = ce_loss
                    else:
                        model_out.loss = ce_loss + z_loss
                    if model_out.metrics is None:
                        model_out.metrics = {}
                    model_out.metrics["CrossEntropyLoss"] = (ce_loss, total_weight)
                    if z_loss is not None:
                        model_out.metrics["ZLoss"] = (z_loss, total_weight)

                self.evaluator.update(batch, model_out)

                # Maybe save internal data
                if self.save_data:
                    for i in range(len(batch["labels"])):
                        saved_data = {}
                        if self.save_data.example_metadata:
                            saved_data["example_metadata"] = batch["metadata"][i]
                        if self.save_data.post_processed_inputs:
                            saved_data["post_processed_inputs"] = {k: v[i].detach().cpu() for k, v in batch.items()
                                                                   if k != "metadata"}
                        if self.save_data.model_internal_data:
                            saved_data["model_internal_data"] = {
                                k: (None if v is None else v[i].detach().cpu())
                                for k, v in model_out.internal.items()}
                        viz_data.append(saved_data)

                if self.console_log_interval and not pbar:
                    if eval_step + 1 == num_eval_batches or (eval_step + 1) % self.console_log_interval == 0:
                        log.info(f"[eval_step={eval_step + 1}/{num_eval_batches}]")

        if logger:
            logger.log_evaluation(self.label, num_eval_batches, num_eval_batches)
        if self.save_data:
            return self.evaluator.compute(), viz_data
        else:
            return self.evaluator.compute()


class LossEvaluatorConfig(BaseConfig):
    """Configuration for a loss evaluation on a single dataset"""

    label: Optional[str] = None
    """Label to use when logging"""

    data: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    """Data to evaluate on"""

    device_batch_size: int = 4
    """Batch size per device"""

    subset_num_batches: Optional[int] = None
    """Number of batches to run on, if None use the entire dataset"""

    max_examples: Optional[int] = None
    """Max number of examples to run on, overrides `subset_num_batches`"""

    console_log_interval: Optional[int] = None
    """How often to log progress to console"""
    
    response_logits_only: bool = True
    """Only return logits for response tokens to save memory"""

    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        config = config.copy()
        if getattr(config, "mm_evaluator", None):
            config.generative_evaluator = LossEvaluatorConfig.update_legacy_settings(config.generative_evaluator)
        if getattr(config, "data", None):
            config.data = DataLoaderConfig.update_legacy_settings(config.data)
        if "reduce_loss_metrics_manually" in config:
            config.pop("reduce_loss_metrics_manually")
        return config

    def build_dataset_evaluator(
            self, 
            model_config: MolmoConfig, 
            device, 
            save_data: SaveEvalDataConfig=None) -> LossEvaluator:
        eval_loader = self.data.build_eval_dataloader(
            model_config=model_config, 
            batch_size=self.device_batch_size,
            for_inference=False,
            include_metadata=save_data and save_data.example_metadata
        )

        if self.max_examples is not None:
            num_batches = max(1, self.max_examples // (self.device_batch_size*get_world_size()))
        elif self.subset_num_batches is not None:
            num_batches = self.subset_num_batches
        else:
            num_batches = len(eval_loader)

        return LossEvaluator(
            label=self.label,
            eval_loader=eval_loader,
            evaluator=LossMetrics(device),
            num_batches=num_batches,
            console_log_interval=self.console_log_interval,
            save_data=save_data,
            response_logits_only=self.response_logits_only
        )
