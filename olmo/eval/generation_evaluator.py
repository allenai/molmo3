"""Class to evaluate models based on their generation outputs"""
import contextlib
import dataclasses
import itertools
import logging
import os
import pickle
from collections import defaultdict
from dataclasses import field
from typing import List, Any, Optional

import torch
import torch.distributed as dist
from olmo.util import flatten_lists
from tqdm import tqdm

from .predictions_evaluator import PredictionsEvaluator
from ..config import BaseConfig
from ..data.data_loader import DataLoaderConfig, skip_eval_batches
from ..message import Points, Points3D, PointsNormal, VideoPoints, VideoTracks, PLACEHOLDER, \
    InterleavedText, DoPoints
from ..nn.beam_search import SamplingConfig, TopKTopPSampler, RepeatedNGramBlockingConstraint, \
    RepetitionPenaltyConstraint, \
    FrequencyPenaltyConstraint
from ..torch_util import (
    get_global_rank,
    get_world_size,
    move_to_device, barrier,
)
import numpy as np


log = logging.getLogger(__name__)


def _render_message_text(message: InterleavedText, metadata: Optional[dict]) -> str:
    """Render `message` as text, writing its groundings as text coordinates.

    Prefer using `message` directly; this is for legacy evaluators that only handle text. A grounding
    that can't be rendered keeps its placeholder, so it scores as a parse failure.
    """
    if PLACEHOLDER not in message.text or not message.multi_modal:
        return message.text
    mm_meta = (metadata or {}).get("mm_metadata") or []
    parts = message.text.split(PLACEHOLDER)
    out = [parts[0]]
    for obj, tail in zip(message.multi_modal, parts[1:]):
        rendered = None
        if isinstance(obj, (Points, Points3D, PointsNormal, DoPoints)):
            toks = []
            for c in obj.coordinates:
                img_ix = int(c[0])
                if not (0 <= img_ix < len(mm_meta) and "image_size" in mm_meta[img_ix]):
                    toks = None
                    break
                w, h = mm_meta[img_ix]["image_size"]
                if not (w > 0 and h > 0):
                    toks = None
                    break
                x, y = c[1] / w * 100.0, c[2] / h * 100.0
                if isinstance(obj, Points3D):
                    toks.append(f'<point3d x="{x:.1f}" y="{y:.1f}" z="{c[3]:.2f}">')
                elif isinstance(obj, PointsNormal):
                    # Mirrors the point3d decoded form: attributes, not a coords= blob. An
                    # unmeasurable surface keeps the point and carries the same keyword the frozen
                    # JSON contract uses, so abstention stays readable rather than inferred from a
                    # magnitude (see olmo.message.PointsNormal).
                    n = c[3:6]
                    if any(v is None for v in n):
                        toks.append(f'<pointn x="{x:.1f}" y="{y:.1f}" normal="not_attainable">')
                    else:
                        flag = obj.flags[len(toks)] if obj.flags is not None and len(toks) < len(obj.flags) else 1
                        conf = ' conf="low"' if int(flag) == 2 else ""
                        toks.append(f'<pointn x="{x:.1f}" y="{y:.1f}" '
                                    f'nx="{n[0]:.4f}" ny="{n[1]:.4f}" nz="{n[2]:.4f}"{conf}>')
                elif isinstance(obj, DoPoints):
                    mv = c[3:6]
                    motion = ('motion="none"' if any(v is None for v in mv) else
                              f'dx="{mv[0]:.2f}" dy="{mv[1]:.2f}" dz="{mv[2]:.2f}"')
                    toks.append(f'<dopoint x="{x:.1f}" y="{y:.1f}" {motion} label="{obj.label or ""}">')
                else:
                    toks.append(f'<point x="{x:.1f}" y="{y:.1f}">')
            # toks is None only on an un-renderable grounding (missing/degenerate image_size) ->
            # keep the PLACEHOLDER so it surfaces as a parse failure. An empty coordinates list
            # (legitimate abstention) leaves toks == [] -> render "" rather than a literal PLACEHOLDER.
            if toks is not None:
                rendered = " ".join(toks)
        out.append(rendered if rendered is not None else PLACEHOLDER)
        out.append(tail)
    return "".join(out)


@dataclasses.dataclass
class PredictionsEvaluators:
    metrics: List[PredictionsEvaluator]

    def __call__(self, predictions, example_metadata, tokenizer, device, output_dir=None):
        # For the sake of backwards compatibility, we convert message outputs into
        # the old-style flattened prediction format with text and points fields
        if "messages" in predictions:
            flat_pred = defaultdict(list)
            for msg_ix, message in enumerate(predictions["messages"]):
                if "predictions_text" not in predictions:
                    flat_pred["predictions_text"].append(
                        _render_message_text(message, example_metadata[msg_ix]))
                if "points" not in predictions:
                    coordinates = []
                    for obj in message.multi_modal:
                        if isinstance(obj, (Points,)):
                            coordinates = obj.coordinates
                            break
                        elif isinstance(obj, (VideoPoints, VideoTracks)):
                            coordinates = [x[1:] for x in obj.coordinates]
                            break
                    flat_pred["points"].append(np.array(coordinates) if coordinates else [])
            predictions = dict(**predictions, **flat_pred)

        inf_metrics = {}
        log.info("Computing metrics...")
        for metric in self.metrics:
            results = metric(example_metadata, predictions, output_dir=output_dir, tokenizer=tokenizer)
            if get_global_rank() == 0:
                for k in results:
                    if k in inf_metrics:
                        log.warning(f"Metric {k} had multiple values")
                inf_metrics.update(results)
        return inf_metrics


@dataclasses.dataclass
class GenerationEvaluator:
    """Evaluates a generative model on a dataset"""
    label: str
    dataloader: Any
    evaluator: PredictionsEvaluators
    n_steps: int
    max_new_tokens: int = 448
    console_log_interval: Optional[int] = None
    barrier_interval: Optional[int] = None
    sampling_parameters: Optional[SamplingConfig] = None
    output_dir: Optional[str] = None
    checkpoint_interval: Optional[int] = None
    """Save partial predictions to `output_dir` every this many steps and resume from them; off if None"""


    def _needs_force_first_point(self) -> bool:
        return any(getattr(m, "requires_force_first_point", False)
                   for m in getattr(self.evaluator, "metrics", []))

    @contextlib.contextmanager
    def _forced_first_point(self, model):
        """Ground every example for the duration of the eval, if any metric asks for it.

        Restored afterwards because the model config outlives this evaluator -- a training run
        evaluates several datasets against the same config, and leaving the flag on would silently
        change how the others generate.
        """
        needed = self._needs_force_first_point()
        if needed and not hasattr(model.config, "force_first_point"):
            log.warning(
                "%s asks for force_first_point, which %s does not support; running without it. "
                "Metrics that need the grounding a refusal would have produced "
                "(positive_f1, presence_auc) will be missing or misleading.",
                self.label, type(model.config).__name__)
            needed = False
        if not needed:
            yield
            return
        previous = model.config.force_first_point
        model.config.force_first_point = True
        try:
            yield
        finally:
            model.config.force_first_point = previous

    def run(self, model, device, autocast_precision, is_distributed, pbar=False, logger=None, output_dir=None):
        with self._forced_first_point(model):
            return self._run(model, device, autocast_precision, is_distributed, pbar, logger,
                             output_dir)

    def _run(self, model, device, autocast_precision, is_distributed, pbar=False, logger=None, output_dir=None):
        eval_dataloader = self.dataloader
        n_steps = self.n_steps
        if n_steps is not None and 0 <= n_steps < len(self.dataloader):
            total_steps = n_steps
        else:
            total_steps = len(eval_dataloader)

        constraints = []
        if self.sampling_parameters is None:
            sampler = None
        else:
            sampling = self.sampling_parameters
            if sampling.top_k is None and sampling.top_p == 1 and sampling.temperature == 0 and not sampling.ngram_size:
                sampler = None
            else:
                sampler = TopKTopPSampler(p=sampling.top_p, k=sampling.top_k, temperature=sampling.temperature)
            if sampling.ngram_size:
                constraints.append(RepeatedNGramBlockingConstraint(ngram_size=sampling.ngram_size))
            if sampling.repetition_penalty:
                constraints.append(RepetitionPenaltyConstraint(penalty=sampling.repetition_penalty))
            if sampling.frequency_penalty:
                constraints.append(FrequencyPenaltyConstraint(penalty=sampling.frequency_penalty))
        all_metadata = []
        predictions = {}
        start_step = 0
        partial_file = self._partial_file(output_dir)
        if partial_file:
            start_step, predictions, all_metadata = self._load_partial(partial_file)
            if start_step:
                log.info(f"Resuming {self.label} from step {start_step}/{total_steps}")
                skip_eval_batches(eval_dataloader, start_step)  # the skipped examples are never loaded
        eval_it = iter(eval_dataloader)
        eval_it = itertools.islice(eval_it, max(0, total_steps - start_step))
        done_init = False
        tok = model.config.build_tokenizer()
        pbar = pbar and get_global_rank() == 0
        for eval_step, batch in enumerate(
                tqdm(eval_it, total=total_steps, initial=start_step, ncols=100, disable=not pbar),
                start=start_step):
            if logger and eval_step % logger.log_interval == 0:
                logger.log_evaluation(self.label, eval_step, total_steps)
            batch_metadata = batch.pop("metadata")
            batch_inference = move_to_device(batch, device)
            with torch.inference_mode():
                with torch.autocast("cuda", enabled=True, dtype=autocast_precision):
                    olmo_gen_output = model.generate(
                        batch=batch_inference,
                        max_steps=self.max_new_tokens,
                        sampler=sampler,
                        constraints=constraints,
                        is_distributed=is_distributed,
                    )
            pred = model.config.post_process(batch, olmo_gen_output, batch_metadata)
            # Drop only padding duplicates (idx >= len). NOT `valid`: SN abstention includes
            # real valid=False rows (sky/non_photo) the evaluator must score for recall/FPR.
            valid_ixs = [i for i, md in enumerate(batch_metadata) if not md.get("_padding", False)]
            all_metadata += [batch_metadata[i] for i in valid_ixs]
            if not predictions:
                predictions = {k: [] for k in pred.keys()}
            for k, v in pred.items():
                for ix in valid_ixs:
                    if v is None:
                        predictions[k].append(None)
                    else:
                        predictions[k].append(v[ix])

            # Log to console.
            if self.console_log_interval and not pbar:
                if eval_step + 1 == n_steps or (eval_step + 1) % self.console_log_interval == 0:
                    log.info(f"[eval_step={eval_step + 1}/{total_steps}]")
            if partial_file and (eval_step + 1) % self.checkpoint_interval == 0:
                self._save_partial(partial_file, eval_step + 1, predictions, all_metadata)

            if self.barrier_interval and (eval_step + 1) % self.barrier_interval == 0:
                # The loop has no collective, so per-rank drift accumulates until the final
                # `barrier()`, where the NCCL watchdog (`NCCL_TIMEOUT_MINUTES`) may kill the wait.
                # Syncing every N steps caps the drift. Safe only because `pad_batches` gives every
                # rank the same `total_steps`; otherwise a rank would wait here forever.
                barrier()

        if len(all_metadata) == 0:
            raise ValueError("No examples in dataset!")
        barrier()
        tokenizer = model.config.build_tokenizer()
        if logger:
            logger.log_evaluation(self.label, total_steps, total_steps)
        metrics = self.evaluator(predictions, all_metadata, tokenizer, device, output_dir)
        if partial_file and os.path.exists(partial_file):
            os.remove(partial_file)
        return metrics

    def _partial_file(self, output_dir):
        if not self.checkpoint_interval or not output_dir or output_dir.startswith("gs://"):
            return None
        return os.path.join(output_dir, f"partial-predictions-rank{get_global_rank()}.pkl")

    def _load_partial(self, path):
        """Step to resume from and what this rank generated before it; ranks that disagree start over"""
        state = None
        if os.path.exists(path):
            with open(path, "rb") as f:
                state = pickle.load(f)
        step = state["step"] if state else 0
        if state and state.get("world_size") != get_world_size():
            log.warning(f"Partial predictions were written by {state.get('world_size')} ranks, now "
                        f"{get_world_size()}; the sharding differs, starting over")
            step = 0
        if dist.is_available() and dist.is_initialized():
            steps = [None] * get_world_size()
            dist.all_gather_object(steps, step)
            if len(set(steps)) > 1:
                log.warning(f"Partial predictions disagree across ranks (steps {steps}); starting over")
                step = 0
        if step == 0:
            return 0, {}, []
        return step, state["predictions"], state["metadata"]

    @staticmethod
    def _save_partial(path, step, predictions, all_metadata):
        tmp = path + ".tmp"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "wb") as f:
            pickle.dump(dict(step=step, world_size=get_world_size(), predictions=predictions,
                             metadata=all_metadata), f)
        os.replace(tmp, path)


class GenerationEvaluatorConfig(BaseConfig):
    """Configuration for an inference evaluator"""

    label: Optional[str] = None
    """Label to use when logging"""

    data: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    """Data to evaluate on"""

    use_default_evaluator: bool = True
    """Whether to use the default evaluator for the dataset"""

    save_predictions: bool = True
    """Whether to save the generated predictions"""

    evaluators: List[PredictionsEvaluator] = ()
    """Evaluators to compute metrics from the generated outputs"""

    max_new_tokens: Optional[int] = None
    """Max number of tokens to generate, 'None' uses the dataset's default"""

    device_batch_size: int = 4
    """Batch size"""

    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    subset_num_batches: Optional[int] = None
    """Number of matches to run on, if None use the entire dataset"""

    max_examples: Optional[int] = None
    """Max number of examples to run on, overrides `subset_num_batches`"""

    console_log_interval: Optional[int] = None
    """How often to log progress to console"""

    barrier_interval: Optional[int] = None
    """Sync the ranks every this many steps, or never when None"""

    include_image: bool = False
    """Include image in the metadata"""

    checkpoint_interval: Optional[int] = None
    """Save partial predictions every this many steps and resume from them; off if None"""

    def build_dataset_evaluator(
        self,
        model_config,
        device,
    ) -> GenerationEvaluator:
        global_batch_size = self.device_batch_size * get_world_size()
        if self.max_examples and self.max_examples > 0:
            max_steps = max(self.max_examples // global_batch_size, 1)
        elif self.subset_num_batches:
            max_steps = self.subset_num_batches
        else:
            max_steps = None

        eval_loader = self.data.build_eval_dataloader(
            model_config=model_config,
            batch_size=self.device_batch_size,
            for_inference=True,
            pad_batches=True,
            max_steps_for_padding=max_steps,
            include_image=self.include_image,
        )
        dataset_cfg = self.data.dataset
        evaluators = list(self.evaluators)
        if self.use_default_evaluator:
            default_evaluator = dataset_cfg.get_default_evaluator()
            if isinstance(default_evaluator, list):
                evaluators += default_evaluator
            elif default_evaluator is not None:
                evaluators.append(default_evaluator)

        if len(evaluators) == 0:
            raise ValueError("No evaluators specified")
        if self.max_new_tokens is None:
            max_new_tokens = dataset_cfg.DEFAULT_MAX_TOKENS
        else:
            max_new_tokens = self.max_new_tokens
        if self.max_examples is not None:
            num_batches = self.max_examples // self.device_batch_size*get_world_size()
        elif self.subset_num_batches is not None:
            num_batches = self.subset_num_batches
        else:
            num_batches = len(eval_loader)

        return GenerationEvaluator(
            label=self.label,
            dataloader=eval_loader,
            evaluator=PredictionsEvaluators(evaluators),
            n_steps=max_steps,
            max_new_tokens=max_new_tokens,
            console_log_interval=self.console_log_interval,
            sampling_parameters=self.sampling,
            checkpoint_interval=self.checkpoint_interval,
            barrier_interval=self.barrier_interval,
        )
