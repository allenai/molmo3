"""Classes the compute metrics given ground truth/prediction pairs"""
import base64
import dataclasses
import io
import json
import logging
import os
from html import escape as html_escape
from pathlib import Path
from typing import ClassVar, List, Dict, Any, Union, Optional

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageDraw
from torch.distributed import barrier

from olmo.config import BasePolymorphicConfig
from ..html_utils import build_html_table, postprocess_prompt, BoxesToVisualize, \
    get_html_image_with_boxes, get_image_collage_coords_from_video_points
from ..io import write_file
from ..torch_util import (
    get_global_rank,
    get_world_size, get_default_device
)
from ..util import flatten_list

log = logging.getLogger(__name__)


@dataclasses.dataclass
class HtmlTable:
    """Returned as a special metric for visualizing predictions"""
    rows: List[Dict[str, Any]]

    def get_html(self):
        return build_html_table(self.rows)


@dataclasses.dataclass
class HtmlPage:
    """A rendered HTML metric; saved to disk by evals, logged to wandb as `wandb.Html` in training"""
    html: str


class PredictionsEvaluator(BasePolymorphicConfig):
    subclass_type: ClassVar[Optional[str]] = "evaluator"

    requires_force_first_point: bool = dataclasses.field(default=False, kw_only=True)
    """Should this evaluator ask the model to ground every example.
    
    If set the evaluator should threshold confidence scores to figure out when the model would refuse
    """

    def __call__(
        self, metadatas, predictions, tokenizer, output_dir=None
    ) -> Dict[str, Union[int, float, HtmlTable]]:
        """
        Compute metrics given predictions and example metadata.

        VERY IMPORTANT: this will be called on each device with just the examples generated on that
        device. Implementations need to sync the results across devices themselves

        Results are only needed for global rank 0
        """
        raise NotImplementedError()


class SavePredictions(PredictionsEvaluator):
    """Save predictions to disk"""
    output_dir: Optional[str] = None
    save_json: bool = True
    save_tokens: bool = False
    save_raw_text: bool = True
    """Save the text before decoding"""
    log_examples: bool = True
    table: bool = True
    output_file: Optional[str] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        if self.output_dir is not None:
            output_dir = self.output_dir
        if output_dir is None:
            return {}
        if not output_dir.startswith("gs://"):
            if not os.path.exists(output_dir):
                Path(output_dir).mkdir(parents=True, exist_ok=True)
        new_tokens = predictions["predictions"]
        prompt_tokens = predictions["prompts"]
        json_data = []
        html_data = []

        n_no_eos = 0
        for tok in new_tokens:
            if not np.any(tok == tokenizer.eos_token_id):
                n_no_eos += 1
        if n_no_eos > 0:
            logging.warning(f"{n_no_eos}/{len(new_tokens)} ({n_no_eos/len(new_tokens):00.4f}) "
                            f"examples have no EOS, your inference tokens might be too short")

        for ex_ix, text in enumerate(predictions["predictions_text"]):
            json_row = dict(prediction=text)
            if self.save_tokens:
                json_row["n_tokens"] = new_tokens[ex_ix].tolist()
            if self.save_raw_text:
                tokens = new_tokens[ex_ix]
                json_row["raw_prediction"] = tokenizer.decode(tokens[tokens >= 0])
            if "messages" in predictions:
                json_row["message"] = predictions["messages"][ex_ix].to_json_dict()
            prompt_text = postprocess_prompt(tokenizer.decode(prompt_tokens[ex_ix][prompt_tokens[ex_ix] >= 0]))
            if tokenizer.adds_space:
                sep = " "
            else:
                sep = ""
            json_row["prompt"] = prompt_text
            if "bmm" in predictions:
                json_row["bmm"] = predictions["bmm"][ex_ix].tolist()
            if "high_res_indices" in predictions:
                json_row["high_res_indices"] = predictions["high_res_indices"][ex_ix].tolist()
            if "points" in predictions:
                json_row["points"] = np.array(predictions["points"][ex_ix]).tolist()

            metadata = metadatas[ex_ix]
            if ex_ix < self.log_examples:
                log.info("*"*30)
                if "example_id" in metadata:
                    log.info(metadata['example_id'])
                log.info(' '.join((prompt_text + sep + text.replace("\n", "\\n")).split()))
            json_row.update({k: v for k, v in metadata.items() if isinstance(v, (str, float, int))})
            try:
                json.dumps(json_row)
            except Exception as e:
                e.add_note(f"Unable to jsonify: {json_row}")
                raise e
            json_data.append(json_row)

        json_file = None
        html_file = None
        metrics = {}

        if self.save_json:
            log.info("Save prediction JSON")
            if get_world_size() > 1 and self.save_json:
                if get_global_rank() == 0:
                    all_predictions = [None]*get_world_size()
                    dist.gather_object(json_data, all_predictions)
                    json_data = flatten_list(all_predictions)
                else:
                    dist.gather_object(json_data, None)
            if get_global_rank() == 0:
                write_file(
                    output_dir,
                    "predictions.json",
                    json.dumps(json_data, indent=2),
                    save_overwrite=True
                )
                log.info(f"done saving json to {output_dir}/predictions.json")
            barrier()
        return metrics


#### Some utility methods PredictionEvaluators can use ####


def get_openai_key():
    key = os.environ.get("OPENAI_API_KEY")
    if key is None:
        raise ValueError("OPENAI_API_KEY environment variable is not set")
    return key


def global_mean(v: List):
    """Computes the global mean of a list of scores, 0 if empty"""
    if get_world_size() == 1:
        return 0 if len(v) == 0 else np.mean(v)
    dev = get_default_device()
    counts = torch.as_tensor([len(v)], dtype=torch.long, device=dev)
    scores = torch.as_tensor([sum(v)], dtype=torch.float64, device=dev)
    dist.reduce(counts, 0)
    dist.reduce(scores, 0)
    counts = counts.item()
    scores = scores.item()
    return 0 if counts == 0 else scores/counts


def global_mean_dict(data: Dict[str, List]):
    """Computes the global mean of a dictionary of lists of scores
    
    IMPORTANT: the dictionaries must have the same keys on all devices 
    """
    if get_world_size() == 1:
        return {k: 0 if len(v) == 0 else np.mean(v) for k, v in data.items()}
    # Sort to ensure devices all agree on the ordering
    keys = sorted(data.keys())
    dev = get_default_device()
    counts = torch.as_tensor([len(data[k]) for k in keys], dtype=torch.long, device=dev)
    scores = torch.as_tensor([np.sum(data[k]) for k in keys], dtype=torch.float64, device=dev)
    dist.reduce(counts, 0)
    dist.reduce(scores, 0)
    return {k: 0 if c == 0 else (s/c) for k, c, s in zip(
        keys,
        counts.cpu().tolist(),
        scores.cpu().tolist()
    )}


def global_sum(v: List):
    """Computes the sum of a list of scores, 0 if empty"""
    if get_world_size() == 1:
        return np.sum(v)
    dev = get_default_device()
    scores = torch.as_tensor([sum(v)], dtype=torch.float64, device=dev)
    dist.reduce(scores, 0)
    return scores.item()


def global_list(v: List):
    """Get a globally aggregated list on node rank 0"""
    if get_world_size() == 1:
        return v
    if get_global_rank() == 0:
        all_predictions = [None]*get_world_size()
        dist.gather_object(v, all_predictions)
        return flatten_list(all_predictions)
    else:
        dist.gather_object(v, None)
        return []


def global_html_table(v: HtmlTable) -> HtmlPage:
    """Globally aggregate `HtmlTable` objects"""
    return HtmlPage(HtmlTable(global_list(v.rows)).get_html())


def annotation_to_box(points, point_dist=4):
    to_show = []
    for point in points:
        if len(point) == 2:
            x, y = point
            to_show.append([x-point_dist, y-point_dist, x+point_dist, y+point_dist])
        else:
            to_show.append(point)
    return to_show


def gather_examples_as_html(
    n_examples, voc, metadatas, predictions,
    scores=None, fix_width=True, pred_points=None, gt_points=None,
    pred_bboxes=None, gt_bboxes=None,
    pred_times_and_points=None, gt_times_and_points=None,
) -> HtmlTable:
    """Builds a HTML table visualization of the predictions"""

    n = len(predictions["predictions"])
    if n_examples is not None:
        # Divide by world size since we will aggregate visualization across all processes
        n = min(n, n_examples)
        n = (n + get_world_size() - 1) // get_world_size()
    rows = []
    new_tokens = predictions["predictions"]
    prompt_tokens = predictions["prompts"]
    bmm = predictions["bmm"] if "bmm" in predictions else None
    high_res_indices = predictions["high_res_indices"] if "high_res_indices" in predictions else None
    for ix in range(n):
        prompt_text = postprocess_prompt(voc.decode(prompt_tokens[ix][prompt_tokens[ix] >= 0]))
        metadata = metadatas[ix]
        pred_seq = new_tokens[ix]
        pred_txt = voc.decode(pred_seq[pred_seq >= 0])

        image_src = None
        if "image_url" in metadata:
            image_src = metadata['image_url']
        elif "image" in metadata and isinstance(metadata["image"], np.ndarray):
            img = Image.fromarray(metadata["image"])
            if high_res_indices is not None:
                img_w, img_h = 128, 128
                num_cols = int(img.size[0] / img_w)

                annotate_boxes = high_res_indices[ix]
                draw = ImageDraw.Draw(img)
                for annotate_index in annotate_boxes:
                    if annotate_index == -1:
                        continue
                    annotate_index = int(annotate_index)
                    row_idx = annotate_index // num_cols
                    col_idx = annotate_index % num_cols

                    x1 = col_idx * img_w
                    y1 = row_idx * img_h
                    x2 = x1 + img_w - 1
                    y2 = y1 + img_h - 1

                    # Draw the rectangle with desired thickness
                    draw.rectangle([x1, y1, x2, y2], outline="red", width=8)

            image_data = io.BytesIO()
            img.save(image_data, format='JPEG')
            image_data = image_data.getvalue()
            image_src = f'data:image/jpeg;base64,{base64.b64encode(image_data).decode()}'
        elif "image" in metadata:
            with Image.open(metadata["image"]) as img:
                image_data = io.BytesIO()
                img.save(image_data, format='JPEG')
                image_data = image_data.getvalue()
            image_src = f'data:image/jpeg;base64,{base64.b64encode(image_data).decode()}'

        row = dict()
        if image_src is not None:
            ex_pred_points, gt_pred_points, ex_pred_bboxes, ex_gt_bboxes = None, None, None, None
            ex_pred_times_and_points, ex_gt_times_and_points = None, None
            if pred_points is not None:
                ex_pred_points = pred_points[ix]
            if gt_points is not None:
                gt_pred_points = gt_points[ix]
            if pred_bboxes is not None:
                ex_pred_bboxes = pred_bboxes[ix]
            if gt_bboxes is not None:
                ex_gt_bboxes = gt_bboxes[ix]
            if pred_times_and_points is not None:
                ex_pred_times_and_points = pred_times_and_points[ix]
            if gt_times_and_points is not None:
                ex_gt_times_and_points = gt_times_and_points[ix]
            if ex_pred_points is None and gt_pred_points is None and ex_pred_bboxes is None and ex_gt_bboxes is None and ex_pred_times_and_points is None and ex_gt_times_and_points is None:
                row["image"] = f"<img style=\"max-height:500px;max-width:500px;height:auto;width:auto;\" src={image_src}><img>"
            else:
                to_show = []
                if ex_pred_points is not None:
                    to_show.append(BoxesToVisualize(annotation_to_box(ex_pred_points), "blue", format="xyxy"))
                if gt_pred_points is not None:
                    to_show.append(BoxesToVisualize(annotation_to_box(gt_pred_points, 3), "green", format="xyxy"))
                if ex_pred_bboxes is not None:
                    to_show.append(BoxesToVisualize(ex_pred_bboxes, "blue", format="xyxy"))
                if ex_gt_bboxes is not None:
                    to_show.append(BoxesToVisualize(ex_gt_bboxes, "green", format="xyxy"))
                if ex_pred_times_and_points:
                    video_w, video_h = metadata['image_size']
                    coords = get_image_collage_coords_from_video_points(
                        ex_pred_times_and_points,
                        video_w, video_h,
                        fps=metadata.get("fake_timestamp_fps", 2),
                    )
                    to_show.extend([BoxesToVisualize(
                        [[abs_x-4, abs_y-4, abs_x+4, abs_y+4]], "blue", format="xyxy"
                    ) for abs_x, abs_y in coords])
                if ex_gt_times_and_points:
                    video_w, video_h = metadata['image_size']
                    coords = get_image_collage_coords_from_video_points(
                        ex_gt_times_and_points,
                        video_w, video_h,
                        fps=metadata.get("fake_timestamp_fps", 2),
                    )
                    to_show.extend([BoxesToVisualize(
                        [[abs_x-5, abs_y-5, abs_x+5, abs_y+5]], "green", format="xyxy"
                    ) for abs_x, abs_y in coords])
                row["image"] = get_html_image_with_boxes(image_src, to_show)
        row["prompt"] = html_escape(prompt_text)
        row["prediction"] = html_escape(pred_txt)

        if bmm is not None:
            row['bmm'] = html_escape(", ".join([f"{bmm_score:0.3f}" for bmm_score in bmm[ix]]))
        if high_res_indices is not None:
            row['high_res_indices'] = html_escape(", ".join([str(int(score)) for score in high_res_indices[ix]]))

        if "answers" in metadata:
            gt = metadata["answers"]
        elif "answer" in metadata:
            gt = metadata["answer"]
        elif "caption" in metadata:
            gt = metadata["caption"]
        else:
            gt = None
        if gt is not None:
            if isinstance(gt, list):
                gt = "<br>".join(html_escape(x) for x in gt)
            else:
                gt = html_escape(gt)
            row["gt"] = gt
        if scores is not None:
            if isinstance(scores[ix], dict):
                for k, v in scores[ix].items():
                    if isinstance(v, str):
                        row[k] = v
                    elif isinstance(v, list):
                        row[k] = "<br>".join(html_escape(x) for x in v)
                    else:
                        row[k] = "" if v is None else f"{v:0.3f}"
            else:
                row["score"] = f"{scores[ix]:0.3f}"

        if "display_in_eval" in metadata and metadata["display_in_eval"]:
            copied_metadata = {k: v for k, v in metadata.items() if isinstance(v, (str, float, int))}
            row['input_metadata'] = json.dumps(copied_metadata)

        rows.append(row)
    return global_html_table(HtmlTable(rows))


def get_gcs_url(output_file):
    assert output_file.startswith("gs://")
    return f"https://storage.cloud.google.com/{output_file[5:]}?authuser=1"
