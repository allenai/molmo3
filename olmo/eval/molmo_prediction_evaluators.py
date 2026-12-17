import dataclasses
import logging
import math
import random
import re
import string
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
from typing import Tuple, List, Dict, Optional, ClassVar

from olmo.config import BaseConfig
from pycocotools import mask as mask_utils

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist
from torch import distributed as dist
from tqdm import tqdm

from olmo.dist_util import get_default_device
from olmo.eval.llm_judge_utils import llm_judge_score
from olmo.eval.mlvu_utils import mlvu_ssc_score, mlvu_summary_score
from olmo.eval.object_tracking_utils import evaluate_video_point_tracking_with_hota
from olmo.eval.predictions_evaluator import PredictionsEvaluator, global_mean, \
    gather_examples_as_html, global_mean_dict, get_openai_key, global_sum
from olmo.eval.temp_compass_utils import temp_compass_score
from olmo.eval.vixmo_caption_utils import eval_vixmo_caption, eval_vixmo_caption2
from olmo.eval.vqa import math_vista_score, vqa_score, anls_metric, relaxed_correctness, \
    scifi_relaxed_correctness, a_okvqa_score, select_mc_option, select_perception_test_option, \
    nextqa_mc, muir_bench_mc, extract_answer_letter, mc_max_letter, mantis_eval_mc, mmmu_score, \
    real_world_qa_score, ego3d_bench_score, \
    select_ego_schema_option
from olmo.eval.vsi_bench_utils import VSI_SCORER_VERSION, vsi_bench_na_score
from olmo.hf_datasets.ai2d import flatten_lists
from olmo.message import Points, VideoPoints
from olmo.preprocessing.point_formatter import extract_image_points, extract_trajectories, \
    extract_multi_image_points
from olmo.torch_util import get_world_size, barrier, get_global_rank, get_local_world_size
from olmo.util import interpolate_frame_scores, normalize_timestamps_and_points, point_to_rle

log = logging.getLogger(__name__)


def is_point_in_region(point: Tuple[float, float], mask: np.ndarray) -> bool:
    """
    Check if the point (x, y) is within the region defined by the boolean mask.

    Parameters:
    - point (tuple of floats): x/y-coordinate of the point
    - mask (2D numpy array): Boolean mask of shape [H, W] representing the region

    Returns:
    - bool: True if the point is within the region, False otherwise
    """
    height, width = mask.shape
    x, y = point

    # Round the coordinates to the nearest integer
    x_int = int(round(x))
    y_int = int(round(y))

    # Check if the rounded point is within the bounds of the image
    if x_int < 0 or x_int >= width or y_int < 0 or y_int >= height:
        return False

    # Check if the point is within the region
    return mask[y_int, x_int]


def compute_precision(row_ind: np.ndarray, col_ind: np.ndarray, preds: np.ndarray, masks: List[np.ndarray]):
    cnt = 0
    for i, j in zip(row_ind, col_ind):
        if is_point_in_region(preds[i], masks[j]):
            cnt += 1
    return cnt / len(preds)


def compute_recall(row_ind: np.ndarray, col_ind: np.ndarray, preds: np.ndarray, masks: List[np.ndarray]):
    cnt = 0
    for i, j in zip(row_ind, col_ind):
        if is_point_in_region(preds[i], masks[j]):
            cnt += 1
    return cnt / len(masks)


def f1_score(precision: float, recall: float, epsilon: float = 0):
    if precision == 0 or recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall + epsilon)


def compute_stepwise_accuracy(ground_truth, predictions, target_bbs):
    def parse_action(action_str):
        action_str = action_str.strip().lower()

        def get_coords(action):
            coords = re.findall(r'\d+(?:\.\d+)?', action)
            return (float(coords[0]), float(coords[1])) if len(coords) >= 2 else ''

        if action_str.startswith("click"):
            return {"type": "click", "coords": get_coords(action_str)}
        elif action_str.startswith("long press"):
            return {"type": "long press", "coords": get_coords(action_str)}
        elif action_str.startswith("type"):
            return {"type": "type", "text": action_str[5:]}
        elif action_str.startswith("scroll"):
            return {"type": "scroll", "direction": action_str.split()[1] if len(action_str.split()) >= 2 else ''}
        elif action_str == "wait":
            return {"type": "wait"}
        elif action_str.startswith("open app"):
            return {"type": "open_app", "app_name": action_str[9:]}
        elif action_str == "navigate home":
            return {"type": "navigate home"}
        elif action_str == "navigate back":
            return {"type": "navigate back"}
        return {"type": None}

    def within_bounding_box(coords, box):
        x, y = coords[0], coords[1]
        bbox_values = re.findall(r'\d+\.\d+', box)
        x1, y1, x2, y2 = [float(val) for val in bbox_values]
        return x1 <= x <= x2 and y1 <= y <= y2

    all_predictions = []
    metrics = []
    for gt_action, pred_action, gt_box in zip(ground_truth, predictions, target_bbs):
        metric = 'incorrect'  # default to a prediction being incorrect until proven otherwise

        gt_parsed = parse_action(gt_action)
        pred_parsed = parse_action(pred_action)
        correct_predictions = 0
        if gt_parsed["type"] == pred_parsed["type"]:
            if gt_parsed["type"] in ["click", "long press"]:
                gt_coords = gt_parsed["coords"]
                if "coords" in pred_parsed and pred_parsed['coords'] != '' and gt_box != None and gt_parsed['coords'] != '':
                    pred_coords = pred_parsed["coords"]
                    if within_bounding_box(pred_coords, gt_box):
                        correct_predictions += 1
                        metric = 'correct'
            elif gt_parsed["type"] == "type" and gt_parsed["text"] == pred_parsed["text"]:
                correct_predictions += 1
                metric = 'correct'
            elif gt_parsed["type"] == "scroll" and gt_parsed["direction"] == pred_parsed["direction"]:
                correct_predictions += 1
                metric = 'correct'
            elif gt_parsed["type"] in ["navigate home", "navigate back", "wait"]:
                correct_predictions += 1  # These actions have no parameters to compare
                metric = 'correct'
            elif gt_parsed["type"] == "open_app" and pred_parsed["app_name"] == gt_parsed["app_name"]:
                correct_predictions += 1
                metric = 'correct'
            else:
                if gt_parsed == pred_parsed:
                    correct_predictions += 1
                    metric = 'correct'
        else:
            # Consider open_app and click on app name equivalent
            if pred_parsed["type"] == "click" and gt_parsed["type"] == "open_app":
                if gt_box not in [None, ''] and "coords" in pred_parsed and pred_parsed['coords'] != '':
                    if within_bounding_box(pred_parsed['coords'], gt_box):
                        correct_predictions += 1
                        metric = 'correct'
        all_predictions.append(correct_predictions)
        metrics.append(metric)
    # max with 1 since its technically possible for a node to get 0 valid examples
    return all_predictions, metrics


class AndroidControlEval(PredictionsEvaluator):

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        new_tokens = predictions["predictions"]
        prompt_tokens = predictions["prompts"]

        targets = []
        preds = []
        target_bbs = []
        for ex_ix, pred_seq in enumerate(new_tokens):
            metadata = metadatas[ex_ix]
            pred_text = tokenizer.decode(pred_seq[pred_seq >= 0])
            if "Action:" in pred_text:
                pred_text = pred_text.split("Action:")[1].strip()

            # Get metadata needed for metrics and vis
            preds.append(pred_text)
            targets.append(metadata["target_action"])
            target_bbs.append(metadata["target_box"])

        accuracy, corrects = compute_stepwise_accuracy(targets, preds, target_bbs)
        """
        if self.n_to_log:
            for ex in range(self.n_to_log):
                wandb.log({
                    #f"{ex}/image": wandb.Image(images[ex], caption=instructions[ex]),
                    f"{ex}/instruction": instructions[ex],
                    f"{ex}/target_answer": targets[ex],
                    f"{ex}/model_answer": preds[ex],
                    f"{ex}/metric": corrects[ex]
                })
        """

        out = {'accuracy': global_mean(accuracy)}
        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, tokenizer, metadatas, predictions, accuracy
            )
        return out


class PointingEval(PredictionsEvaluator):

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        scores = defaultdict(list)
        pred_points = []
        gt_points = []
        for ex_ix, metadata in enumerate(metadatas):
            answer_points = metadata["gt_points"]
            masks = metadata["masks"]
            image_w, image_h = metadata["image_size"]
            if "points" in predictions:
                abs_preds = predictions["points"][ex_ix]
                if len(abs_preds):
                    abs_preds = np.array(abs_preds)[:, -2:]
            else:
                pred = predictions["predictions_text"][ex_ix]
                abs_preds = extract_image_points(pred, image_w, image_h)

            if len(answer_points) == 0:
                precision = recall = f1 = float(abs_preds is None or len(abs_preds) == 0)
                abs_gts = None
            else:
                abs_gts = answer_points
                if len(abs_preds) == 0:
                    precision = recall = f1 = 0.0
                else:
                    abs_preds = np.array(abs_preds)
                    dists = cdist(abs_preds, abs_gts)
                    row_ind, col_ind = linear_sum_assignment(dists)
                    precision = compute_precision(row_ind, col_ind, abs_preds, masks)
                    recall = compute_recall(row_ind, col_ind, abs_preds, masks)
                    f1 = f1_score(precision, recall)
            scores["precision"].append(precision)
            scores["recall"].append(recall)
            scores["f1"].append(f1)

            pred_points.append(abs_preds)
            gt_points.append(abs_gts)

        out = {}

        if "was_lowered" in metadatas[0]:
            # Get a score with and without lowering
            lowered = np.array([(x["was_lowered"] or x["was_lowered"] is None) for x in metadatas])
            nocase = np.array([(not x["was_lowered"] or x["was_lowered"] is None) for x in metadatas])
            for k in sorted(scores):
                v = np.array(scores[k])
                out[k] = global_mean(v[nocase])
                out[f"{k}_lower"] = global_mean(v[lowered])
        else:
            out = global_mean_dict(scores)

        if self.n_to_log:
            per_example_scores = [{k: scores[k][i] for k in scores} for i in range(len(metadatas))]
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, tokenizer, metadatas, predictions, per_example_scores,
                pred_points=pred_points, gt_points=gt_points
            )
        return out


class PointCountEval(PredictionsEvaluator):

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        model_outputs = predictions["predictions_text"]
        vocab = tokenizer
        all_scores = defaultdict(list)
        per_category_scores = defaultdict(list)
        gt_counts_per_device = []
        pred_points = []
        gt_points = []
        for ex_ix, original_pred in enumerate(model_outputs):
            metadata = metadatas[ex_ix]
            pred = original_pred.lower().rstrip(".").strip()
            gt = metadata["count"]

            pred_int = None
            parts = pred.split()

            if parts:
                try:
                    pred_int = int(parts[-1].strip(". "))
                except ValueError:
                    pass

                if pred_int is None:
                    if parts[-1] in WORD_TO_NUM:
                        pred_int = WORD_TO_NUM[parts[-1]]

            if pred_int is None:
                match = re.match(".*a total of ([0-9]+).*", pred)
                if match:
                    pred_int = int(match.group(1))

            if pred_int is None:
                match = re.match(".*\\bnone\\b.*", pred, re.IGNORECASE)
                if match:
                    pred_int = 0

            if pred_int is None:
                if "points" in predictions:
                    pred_int = len(predictions["points"][ex_ix])
                else:
                    pred_int = len(extract_image_points(pred, 100, 100))

            if pred_int is None:
                correct, close, valid = 0, 0, False
            else:
                correct = gt == pred_int
                close = abs(gt - pred_int) <= 1
                valid = True
            all_scores["close"].append(close)
            all_scores["valid"].append(valid)
            all_scores["correct"].append(correct)

            per_category_scores[int(gt)].append(correct)
            gt_counts_per_device.append(int(gt))

            abs_preds = None
            abs_gts = None
            if "image_size" in metadata:
                image_w, image_h = metadata["image_size"]
                try:
                    if len(re.findall(r"(\d+\.\d+),\s*(\d+\.\d+)", original_pred)) > 0:
                        abs_preds = np.array(extract_image_points(original_pred, image_w, image_h))
                except Exception as e:
                    print("Failed extracting pred points with error - ", e)
                    abs_preds = None
                try:
                    if "points" in metadata:
                        abs_gts = metadata["metadata/points"]
                except Exception as e:
                    print("Failed extracting gt points with error - ", e)
                    abs_gts = None
            pred_points.append(abs_preds)
            gt_points.append(abs_gts)

        num_examples_per_device = torch.tensor(len(model_outputs), dtype=torch.int32, device=torch.device("cuda"))
        num_examples = torch.zeros(get_world_size(), dtype=torch.int32, device=torch.device("cuda"))
        dist.all_gather_into_tensor(num_examples, num_examples_per_device)
        max_num_examples = num_examples.detach().cpu().max().item()
        gt_counts_per_device = torch.tensor(gt_counts_per_device, dtype=torch.int32, device=torch.device("cuda"))
        gt_counts_per_device = torch.cat(
            [gt_counts_per_device, torch.full((max_num_examples - len(model_outputs),), -1, dtype=torch.int32, device=torch.device("cuda"))],
            dim=0,
        )
        gt_counts = torch.zeros(get_world_size() * max_num_examples, dtype=torch.int32, device=torch.device("cuda"))
        dist.all_gather_into_tensor(gt_counts, gt_counts_per_device)
        gt_counts = gt_counts.detach().cpu().numpy()
        gt_counts = np.sort(np.unique(gt_counts[gt_counts >= 0]))

        out = global_mean_dict(all_scores)
        for k in gt_counts:
            out[f"correct_{k}"] = global_mean(per_category_scores[k])

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, all_scores["correct"],
                pred_points=pred_points, gt_points=gt_points
            )
        counting_scores = {k: out[k] for
                           k in list(out.keys()) if k.startswith("correct_")}
        out["per_category_average"] = np.mean(list(counting_scores.values()))
        return out


def _math_vista_score(args):
    return math_vista_score(*args)


class MathVistaEval(PredictionsEvaluator):

    n_to_log: Optional[int] = None
    n_threads: int = 4

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        new_tokens = predictions["predictions"]
        prompt_tokens = predictions["prompts"]
        vocab = tokenizer

        _args = []
        for ex_ix, pred_seq in enumerate(new_tokens):
            pred = vocab.decode(pred_seq[pred_seq >= 0]).strip()
            _args.append((pred, metadatas[ex_ix], get_openai_key()))

        scores = []
        barrier()
        with ThreadPoolExecutor(max_workers=self.n_threads) as pool:
            for score in pool.map(_math_vista_score, _args):
                scores.append(score)
        barrier()

        out = dict(score=global_mean(scores))
        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, scores)
        return out


class VqaEval(PredictionsEvaluator):
    score_fn: str = "vqa_score"
    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        response_text = predictions["predictions_text"]
        vocab = tokenizer
        score_lists = defaultdict(list)

        for ex_ix, pred in enumerate(response_text):
            metadata = metadatas[ex_ix]
            if "answer" in metadata:
                answers = metadata["answer"]
            elif "answers" in metadata:
                answers = metadata["answers"]
            else:
                answers = None
            if isinstance(answers, str):
                answers = [answers]

            pred = pred.strip()
            if "Answer:" in pred:
                pred = pred.split("Answer:")[1].strip()
                pred_long = pred
            elif "\n" in pred:
                preds = [" ".join(x.strip().split()) for x in pred.split("\n")]
                counts = Counter(preds)
                max_count = max(counts.values())
                pred = [x for x in preds if counts[x] == max_count][0]
            else:
                pred = " ".join(pred.strip().split())

            for metric in self.score_fn.split(","):
                if metric == "vqa_score":
                    score = vqa_score(answers, pred)
                elif metric == 'llm_judge':
                    score = llm_judge_score(answers, pred, get_openai_key())
                elif metric == "ansl":
                    score = max(anls_metric(ref, pred) for ref in answers)
                elif metric == "relaxed_correctness":
                    score = max(relaxed_correctness(ans, pred) for ans in answers)
                elif metric == "scifi_relaxed_correctness":
                    score = max(scifi_relaxed_correctness(ans, pred) for ans in answers)
                elif metric == "a_okvqa_score":
                    score = a_okvqa_score(answers, pred)
                elif metric == "em":
                    score = pred.lower() in [x.lower() for x in answers]
                elif metric == "em_start":
                    pred = pred.lower()
                    pred = pred.strip().lstrip()  # deal with " B. ped"

                    answer = answers[0].lower().strip().lstrip()  # match "B." to even "B)" or "B"
                    answer = answer[0]

                    # Limitation - might match even if pred is "A ball is seen" and GT is A.
                    score = pred.startswith(answer)

                elif metric == "mc":
                    options = metadata["option_names"]
                    get_answer_idx = select_mc_option(pred, options)
                    score = get_answer_idx == metadata["answer_idx"]
                elif metric == "perception_test_mc":
                    get_answer_idx = select_perception_test_option(pred)
                    score = get_answer_idx == metadata["answer_idx"]
                elif metric == "ego_schema_mc":
                    options = metadata["options"]
                    get_answer_idx = select_ego_schema_option(pred, options)
                    score = int(get_answer_idx) == int(metadata["answer_idx"])
                elif metric == "nextqa_mc":
                    options = metadata["options"]
                    answer = answers[0]
                    score = nextqa_mc(answer, pred, options)
                elif metric == "muir_bench_mc":
                    options = metadata["options"]
                    answer = string.ascii_uppercase[metadata["answer_idx"]]
                    score = muir_bench_mc(answer, pred, options)
                elif metric == "mantis_eval_mc":
                    options = metadata["options"]
                    answer = answers[0]
                    question_type = metadata["question_type"]
                    score = mantis_eval_mc(answer, pred, options, question_type)
                elif metric in ["mc_ai2d_transparent", "mc_ai2d_opaque"]: # mc split by transparency
                    has_transparent_box = metadata["has_transparent_box"]
                    abc_label = metadata["abc_label"]
                    # for abc_label, either evaluate on opaque or transparent boxes
                    if abc_label:
                        if metric == "mc_ai2d_transparent" and not has_transparent_box:
                            continue
                        elif metric == "mc_ai2d_opaque" and has_transparent_box:
                            continue
                    options = metadata["option_names"]
                    get_answer_idx = select_mc_option(pred, options)
                    score = get_answer_idx == metadata["answer_idx"]
                elif metric == "mmmu_score":
                    score = mmmu_score(answers, pred, metadata)
                elif metric == "real_world_qa_score":
                    score = real_world_qa_score(metadata["answer"], pred, metadata)
                elif metric == "seed_bench_score":
                    options = list("abcd".upper())
                    get_answer_idx = select_mc_option(pred, options)
                    score = get_answer_idx == metadata["metadata/answer_idx"][ex_ix]
                    data_type = metadata["metadata/data_type"][ex_ix].decode("utf-8")
                    score_lists[f"seed_bench_{data_type}_score"].append(score)
                elif metric == "math_vista_score":
                    score = math_vista_score(metadata["answer"], pred, metadata, get_openai_key())
                else:
                    raise NotImplementedError(metric)
                score_lists[metric].append(score)
                if "sample_difficulty" in metadata:
                    score_lists[f"{metric}_{metadata['sample_difficulty']}"].append(score)
                # FIXME Removed for now since this breaks multi-node eval by leading to different
                #  GPUs having different metrics
                # if "task_type" in metadata:
                #     score_lists[f"{metric}_{metadata['task_type']}"].append(score)

        if "is_human" in metadatas[0]:
            is_human = np.array([x["is_human"] for x in metadatas])
            for k, v in list(score_lists.items()):
                score_lists[f"{k}_human"] = np.array(v)[is_human]
                score_lists[f"{k}_aug"] = np.array(v)[np.logical_not(is_human)]

        out = global_mean_dict(score_lists)
        if self.n_to_log:
            score_to_log = score_lists[self.metric[0]]
            if len(score_to_log) != len(metadatas):
                score_to_log = None
            logging.warning(f"{get_global_rank()} gather examples")
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, score_to_log)
            logging.warning(f"{get_global_rank()} DONE ")
        return out


WORD_TO_NUM = {
    'one': 1,
    'two': 2,
    'three': 3,
    'four': 4,
    'five': 5,
    'six': 6,
    'seven': 7,
    'eight': 8,
    'nine': 9,
    'zero': 0,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20
}


class ClockEval(PredictionsEvaluator):
    METRICS: ClassVar[List[str]] = [
        "overall_close",
        "overall_exact",
        "correctly_declines_to_answer",
        "all_correct",
        "all_close",
        "hour_correct",
        "minute_correct",
        "second_correct",
        "minute_close",
        "second_close",
    ]

    n_to_log: Optional[int] = None
    is_test: bool = False

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        new_tokens = predictions["predictions"]
        prompt_tokens = predictions["prompts"]
        err_threshold = 1 if self.is_test else 3
        all_scores = []
        for ex_ix, pred_seq in enumerate(new_tokens):
            pred = tokenizer.decode(pred_seq[pred_seq >= 0]).strip()
            metadata = metadatas[ex_ix]
            scores = {}
            hour = metadata["hour"]
            if self.is_test and hour == 12:
                hour = 0
            minute = metadata["minute"]
            if self.is_test and minute == 60:
                minute = 0
            second = metadata["second"]
            answerable = hour > -1 or minute > -1 or second > -1

            scores["gt"] = f"{hour}:{minute}:{second}"
            if not answerable:
                scores["correctly_declines_to_answer"] = ":" not in pred
                scores["overall_close"] = scores["correctly_declines_to_answer"]
                scores["overall_exact"] = scores["correctly_declines_to_answer"]
                all_scores.append(scores)
                continue

            # pred = inputs["metadata/text"][ex_ix].decode("utf-8")
            parts = pred.split(":")
            try:
                pred_hour = int(parts[0].split()[-1])
                if "PM" in pred and not self.is_test:
                    pred_hour += 12
                if self.is_test and pred_hour >= 12:
                    pred_hour -= 12
                hour_correct = (pred_hour == hour) or (hour == 0 and pred_hour == 12)
            except (ValueError, IndexError):
                hour_correct = False
            scores["hour_correct"] = hour_correct

            try:
                minute_pred = int(parts[1].split()[0])
                if self.is_test and minute_pred == 60:
                    minute_pred = 0
                minute_correct = minute_pred == minute
                minute_close = abs(minute_pred - minute) <= err_threshold
                if self.is_test:
                    minute_close = minute_close or abs(minute_pred - minute) == 59
            except (ValueError, IndexError):
                minute_correct = 0
                minute_close = 0
            scores["minute_correct"] = minute_correct
            scores["minute_close"] = minute_close

            if second != -1:
                try:
                    second_pred = int(parts[2].split()[0])
                    second_correct = second_pred == second
                    second_close = abs(second_pred - second) <= err_threshold
                except (ValueError, IndexError):
                    second_correct = 0
                    second_close = 0
                scores["second_correct"] = second_correct
                scores["second_close"] = second_close
                scores["all_correct"] = minute_correct and hour_correct and second_correct
                scores["all_close"] = minute_close and hour_correct and second_close
            else:
                scores["all_correct"] = minute_correct and hour_correct
                scores["all_close"] = minute_close and hour_correct
                if self.is_test:
                    scores["all_close"] = scores["all_close"] or (
                        abs(hour * 60 + minute - (pred_hour * 60 + minute_pred)) == 719
                    )

            # FIXME can we remove?
            scores["overall_close"] = scores["all_close"]
            scores["overall_exact"] = scores["all_correct"]
            all_scores.append(scores)

        to_show = []
        for score in all_scores:
            to_show.append({k: score[k] for k in ["overall_close", "overall_exact"]})

        out = {}
        for k in self.METRICS:
            out[k] = global_mean([x[k] for x in all_scores if k in x])
        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, tokenizer, metadatas, predictions, to_show)
        return out


def compute_area(bbox: list, invalid: float=None) -> float:
    x1, y1, x2, y2 = bbox

    if (x2 <= x1) or (y2 <= y1):
        area = invalid
    else:
        area = (x2 - x1) * (y2 - y1)

    return area


def compute_iou(bbox1: list, bbox2: list, verbose: bool=False):
    x1, y1, x2, y2 = bbox1
    x1_, y1_, x2_, y2_ = bbox2

    x1_in = max(x1, x1_)
    y1_in = max(y1, y1_)
    x2_in = min(x2, x2_)
    y2_in = min(y2, y2_)

    intersection = compute_area(bbox=[x1_in, y1_in, x2_in, y2_in], invalid=0.0)
    area1 = compute_area(bbox1, invalid=0)
    area2 = compute_area(bbox2, invalid=0)
    union = area1 + area2 - intersection
    iou = intersection / (union + 1e-6)

    if verbose:
        return iou, intersection, union

    return iou


def compute_ious(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


TEMPORAL_ASPECTS = [
    "action",
    "direction",
    "speed",
    "order",
    "attribute_change",
]
FINE_GRAINED_TEMPORAL_ASPECTS = [
    "fine-grained action",
    "coarse-grained action",
    "object motion",
    "camera motion",
    "absolute speed",
    "relative speed",
    "order",
    "color & light change",
    "size & shape change",
    "combined change",
    "other change",
]
TEMP_COMPASS_TASKS = ["multi-choice", "yes_no", "caption_matching", "captioning"]


class QVHighlightsEval(PredictionsEvaluator):

    n_to_log: Optional[int] = None
    iou_threshold: float = 0.5

    def parse_segments(self, text):
        """
        Parse temporal segments from text output.
        Expected format: "[start1-end1], [start2-end2], ..."
        Returns a list of [start, end] pairs.
        """
        segments = []
        # Look for patterns like [X-Y] or (X-Y) or X-Y
        pattern = r'[\[\(]?(\d+\.?\d*)\s*-\s*(\d+\.?\d*)[\]\)]?'
        matches = re.finditer(pattern, text)

        for match in matches:
            try:
                start = float(match.group(1))
                end = float(match.group(2))

                # Limitation: If the model generates invalid segments, the evaluation does not penalise that
                if start < end:  # Ensure valid segment.
                    segments.append([start, end])
            except (ValueError, IndexError):
                continue

        return segments

    def compute_iou(self, segment1, segment2):
        """
        Compute IoU (Intersection over Union) between two temporal segments.
        """
        start1, end1 = segment1
        start2, end2 = segment2

        # Calculate intersection
        intersection_start = max(start1, start2)
        intersection_end = min(end1, end2)

        if intersection_end <= intersection_start:
            return 0.0  # No intersection

        intersection = intersection_end - intersection_start

        # Calculate union
        union = (end1 - start1) + (end2 - start2) - intersection

        return intersection / union if union > 0 else 0.0

    def compute_metrics(self, pred_segments, gt_segments):
        """
        Compute precision, recall, and F1 score for predicted segments.
        Uses IoU threshold to determine if a prediction matches a ground truth segment.
        """
        if not gt_segments:
            if not pred_segments:
                return 1.0, 1.0, 1.0  # Both empty, perfect match
            return 0.0, 0.0, 0.0  # No ground truth but predictions exist

        if not pred_segments:
            return 0.0, 0.0, 0.0  # No predictions

        # For each ground truth segment, find the best matching prediction
        gt_matched = [False] * len(gt_segments)
        pred_matched = [False] * len(pred_segments)

        # Create IoU matrix
        iou_matrix = np.zeros((len(gt_segments), len(pred_segments)))
        for i, gt_seg in enumerate(gt_segments):
            for j, pred_seg in enumerate(pred_segments):
                iou_matrix[i, j] = self.compute_iou(gt_seg, pred_seg)

        # Match segments greedily based on IoU
        for i in range(len(gt_segments)):
            for j in range(len(pred_segments)):
                if iou_matrix[i, j] >= self.iou_threshold and not gt_matched[i] and not pred_matched[j]:
                    gt_matched[i] = True
                    pred_matched[j] = True

        # Calculate metrics
        true_positives = sum(pred_matched)
        precision = true_positives / len(pred_segments) if pred_segments else 0.0
        recall = true_positives / len(gt_segments) if gt_segments else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return precision, recall, f1

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        new_tokens = predictions["predictions"]
        vocab = tokenizer

        precisions = []
        recalls = []
        f1_scores = []
        referred_avg = []
        not_referred_avg = []
        saliency_diff_avg = []

        bmm = predictions["bmm"] if "bmm" in predictions else None
        # get the frame times
        frame_time_stamps = predictions["frame_time_stamps"] if "frame_time_stamps" in predictions else None

        for ex_ix, pred_seq in enumerate(new_tokens):
            metadata = metadatas[ex_ix]
            pred_text = vocab.decode(pred_seq[pred_seq >= 0]).strip()

            # Get ground truth segments
            gt_segments = metadata["relevant_windows"]

            if bmm and frame_time_stamps:
                frame_time_stamps_instance = frame_time_stamps[ex_ix]
                num_frames = len(frame_time_stamps_instance)
                frame_time_mask = np.zeros(num_frames, dtype=bool)

                for gt_instance in gt_segments:
                    frame_time_mask[(gt_instance[0] <= frame_time_stamps_instance) & (frame_time_stamps_instance <= gt_instance[1])] = True

                predicted_frame_scores = bmm[ex_ix][:num_frames]
                referred_scores = predicted_frame_scores[frame_time_mask]
                not_referred_scores = predicted_frame_scores[~frame_time_mask]

                if len(referred_scores) > 0:  # Only add scores if there are referred regions
                    referred_avg.append(np.sum(referred_scores) / (len(referred_scores) + 1e-6))
                if len(not_referred_scores) > 0:  # Only add scores if there are non referred regions
                    not_referred_avg.append(np.sum(not_referred_scores) / (len(not_referred_scores) + 1e-6))

                num_gt_frames = len(metadata["scaled_avg_scores"])
                if num_gt_frames == num_frames:
                    saliency_score_diff = np.sum(np.abs(predicted_frame_scores - metadata["scaled_avg_scores"]))
                elif num_frames > num_gt_frames:  # Interpolate to the set with the higher count
                    saliency_score_diff = np.sum(np.abs(predicted_frame_scores - interpolate_frame_scores(metadata["scaled_avg_scores"], num_frames)))
                else:
                    saliency_score_diff = np.sum(np.abs(interpolate_frame_scores(predicted_frame_scores, num_gt_frames) - metadata["scaled_avg_scores"]))
                saliency_diff_avg.append(saliency_score_diff / num_frames)

            # Parse predicted segments
            pred_segments = self.parse_segments(pred_text)

            # Compute metrics
            precision, recall, f1 = self.compute_metrics(pred_segments, gt_segments)

            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)

        # Aggregate metrics
        out = {
            "precision": global_mean(precisions),
            "recall": global_mean(recalls),
            "f1": global_mean(f1_scores)
        }
        if referred_avg and not_referred_avg:
            out["referred_avg"] = global_mean(referred_avg)
            out["not_referred_avg"] = global_mean(not_referred_avg)
        if len(saliency_diff_avg) > 0:
            out["saliency_diff_avg"] = global_mean(saliency_diff_avg)

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, f1_scores
            )

        return out


class TempCompassEval(PredictionsEvaluator):
    TEMPORAL_ASPECTS: ClassVar[List[str]] = ['action', 'attribute_change', 'direction', 'order', 'speed']
    task: str = "all"
    disable_api: bool = False
    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        if self.task == "all":
            tasks = TEMP_COMPASS_TASKS
        elif self.task == "internal":
            tasks = ["multi-choice", "yes_no", "caption_matching"]
        else:
            tasks = [self.task]
        response_text = predictions["predictions_text"]
        vocab = tokenizer
        score_lists = defaultdict(list)

        for ex_ix, pred_seq in enumerate(response_text):
            metadata = metadatas[ex_ix]
            task = metadata["task"]
            aspect = metadata['temporal_aspect']
            pred = pred_seq.strip()
            score = temp_compass_score(
                pred, metadata, get_openai_key(), use_api=not self.disable_api,
            )
            score_lists[task].append(score)
            score_lists["all"].append(score)
            score_lists[f"{task}_{aspect}"].append(score)

            if "sample_difficulty" in metadata:
                score_lists[f"{task}_{metadata['sample_difficulty']}"].append(score)
                score_lists[f"all_{metadata['sample_difficulty']}"].append(score)

        out = {}
        for k in tasks:
            out[k] = global_mean(score_lists[k])
            if "sample_difficulty" in metadatas[0]:
                out[f"{k}_easy"] = global_mean(score_lists[f"{k}_easy"])
                out[f"{k}_medium"] = global_mean(score_lists[f"{k}_medium"])
                out[f"{k}_hard"] = global_mean(score_lists[f"{k}_hard"])
            for aspect in self.TEMPORAL_ASPECTS:
                out[f"{k}_{aspect}"] = global_mean(score_lists[f"{k}_{aspect}"])

        out["all"] = global_mean(score_lists["all"])
        if "sample_difficulty" in metadatas[0]:
            out["all_easy"] = global_mean(score_lists["all_easy"])
            out["all_medium"] = global_mean(score_lists["all_medium"])
            out["all_hard"] = global_mean(score_lists["all_hard"])

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, score_lists["all"]
            )
        return out


class TomatoEval(PredictionsEvaluator):
    reasoning_type_choices: ClassVar[List[str]] = [
        "count",
        "direction",
        "rotation",
        "shape&trend",
        "velocity&frequency",
        "visual_cues"
    ]

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        predictions_text = predictions["predictions_text"]
        vocab = tokenizer

        scores = {k: [] for k in self.reasoning_type_choices}
        all_scores = []
        for ex_ix, pred_seq in enumerate(predictions_text):
            metadata = metadatas[ex_ix]
            pred = pred_seq.strip()
            options = metadata["option_names"]
            # Tomato uses a LLM to find the answer option, but our model is trained for short
            # answer formats should it should not be needed
            get_answer_idx = select_mc_option(pred, options)
            score = get_answer_idx == metadata["answer_idx"]
            all_scores.append(score)
            scores[metadatas[ex_ix]["reasoning_type"]].append(score)

        out = global_mean_dict(scores)
        out["all"] = global_mean(all_scores)
        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, all_scores)
        return out


VIDEO_MME_CATEGORIES = [
    "Knowledge",
    "Film & Television",
    "Sports Competition",
    "Artistic Performance",
    "Life Record",
    "Multilingual"
]
VIDEO_MME_SUB_CATEGORIES = [
    "Humanity & History",
    "Literature & Art",
    "Biology & Medicine",
    "Finance & Commerce",
    "Astronomy",
    "Geography",
    "Law",
    "Life Tip",
    "Technology",
    "Animation",
    "Movie & TV Show",
    "Documentary",
    "News Report",
    "Esports",
    "Basketball",
    "Football",
    "Athletics",
    "Other Sports",
    "Stage Play",
    "Magic Show",
    "Variety Show",
    "Acrobatics",
    "Handicraft",
    "Food",
    "Fashion",
    "Daily Life",
    "Travel",
    "Pet & Animal",
    "Exercise",
    "Multilingual"
]
VIDEO_MME_TASK_CATEGORIES = [
    "Temporal Perception",
    "Spatial Perception",
    "Attribute Perception",
    "Action Recognition",
    "Object Recognition",
    "OCR Problems",
    "Counting Problem",
    "Temporal Reasoning",
    "Spatial Reasoning",
    "Action Reasoning",
    "Object Reasoning",
    "Information Synopsis",
]


class VideoMMEEval(PredictionsEvaluator):
    TASK_TYPES: ClassVar[List[str]] = [
        'Action Reasoning', 'Action Recognition', 'Attribute Perception', 'Counting Problem',
        'Information Synopsis', 'OCR Problems', 'Object Reasoning', 'Object Recognition',
        'Spatial Perception', 'Spatial Reasoning', 'Temporal Perception', 'Temporal Reasoning'
    ]
    CATEGORIES: ClassVar[List[str]] = [
        'Acrobatics', 'Animation', 'Astronomy', 'Athletics', 'Basketball', 'Biology & Medicine',
        'Daily Life', 'Documentary', 'Esports', 'Exercise', 'Fashion', 'Finance & Commerce',
        'Food', 'Football', 'Geography', 'Handicraft', 'Humanity & History', 'Law', 'Life Tip',
        'Literature & Art', 'Magic Show', 'Movie & TV Show', 'Multilingual', 'News Report',
        'Other Sports', 'Pet & Animal', 'Stage Play', 'Technology', 'Travel', 'Variety Show'
    ]

    duration: str = "all"
    n_to_log: Optional[int] = None

    def extract_characters_regex(self, s):
        s = s.strip()
        answer_prefixes = [
            "The best answer is",
            "The correct answer is",
            "The answer is",
            "The answer",
            "The best option is"
            "The correct option is",
            "Best answer:"
            "Best option:",
            "Answer:",
            "Option:",
            "The correct answer",
            "The correct option",
        ]
        for answer_prefix in answer_prefixes:
            s = s.replace(answer_prefix, "")

        if len(s.split()) > 10 and not re.search("[ABCD]", s):
            return ""
        matches = re.search(r'[ABCD]', s)
        if matches is None:
            return ""
        return matches[0]

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        durations = ["short", "medium", "long"] if self.duration == "all" else [self.duration]
        predictions_text = predictions["predictions_text"]
        vocab = tokenizer
        score_lists = defaultdict(list)

        for ex_ix, pred_seq in enumerate(predictions_text):
            metadata = metadatas[ex_ix]
            pred = pred_seq.strip()
            pred = self.extract_characters_regex(pred)
            answer = metadata["answer"]
            if pred == "":
                # I am not sure why, but the original code skipped if the extraction is an empty string
                continue
            score = pred == answer

            score_lists["all"].append(score)

            duration = metadata["duration"]
            score_lists[f"{duration}"].append(score)

            if "sample_difficulty" in metadata:
                score_lists[f"{duration}_{metadata['sample_difficulty']}"].append(score)
                score_lists[f"all_{metadata['sample_difficulty']}"].append(score)

            score_lists[f"all_category_{metadata['sub_category']}"].append(score)
            score_lists[f"all_task_{metadata['task_type']}"].append(score)

            if duration in ["medium", "long"]:
                score_lists["medium_long"].append(score)
                if "sample_difficulty" in metadata:
                    score_lists[f"medium_long_{metadata['sample_difficulty']}"].append(score)

        out = {}
        for k in durations:
            out[f"{k}"] = global_mean(score_lists[f"{k}"])
        out["all"] = global_mean(score_lists["all"])
        out["medium_long"] = global_mean(score_lists["medium_long"])

        if "sample_difficulty" in metadatas[0]:
            for k in durations + ["all", "medium_long"]:
                out[f"{k}_easy"] = global_mean(score_lists[f"{k}_easy"])
                out[f"{k}_medium"] = global_mean(score_lists[f"{k}_medium"])
                out[f"{k}_hard"] = global_mean(score_lists[f"{k}_hard"])

        for category in self.CATEGORIES:
            out[f"all_category_{category}"] = global_mean(score_lists[f"all_category_{category}"])
        for task_type in self.TASK_TYPES:
            out[f"all_task_{task_type}"] = global_mean(score_lists[f"all_task_{task_type}"])

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, score_lists["all"]
            )
        return out


def _mlvu_gen_score(args):
    task_type = args.pop("task_type")
    if task_type == "sub_scene":
        return mlvu_ssc_score(**args)
    else:
        return mlvu_summary_score(**args)


class MLVUGenEval(PredictionsEvaluator):

    n_to_log: Optional[int] = None
    n_threads: int = 4


    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        new_tokens = predictions["predictions"]
        prompt_tokens = predictions["prompts"]
        vocab = tokenizer

        _args = []
        for ex_ix, pred_seq in enumerate(new_tokens):
            pred = vocab.decode(pred_seq[pred_seq >= 0]).strip()
            _args.append(
                dict(
                    task_type=metadatas[ex_ix]["task_type"],
                    prediction=pred,
                    metadata=metadatas[ex_ix],
                    openai_api_key=get_openai_key()
                )
            )

        scores = []
        barrier()
        with ThreadPoolExecutor(max_workers=self.n_threads) as pool:
            for score in pool.map(_mlvu_gen_score, _args):
                scores.append(score)
        barrier()

        score_lists = defaultdict(list)
        for score in scores:
            for k, v in score.items():
                score_lists[k].append(v)
        resolved_metrics = global_mean_dict(score_lists)
        if self.n_to_log:
            resolved_metrics["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, [sum(score.values()) for score in scores]
            )

        mlvu_sub_scene_scores = {k: resolved_metrics[k] for
                                 k in list(resolved_metrics.keys()) if k.startswith("sub_scene_")}
        resolved_metrics["sub_scene_total"] = np.sum(list(mlvu_sub_scene_scores.values()))
        mlvu_summary_scores = {k: resolved_metrics[k] for
                               k in list(resolved_metrics.keys()) if k.startswith("summary_")}
        resolved_metrics["summary_total"] = np.sum(list(mlvu_summary_scores.values()))
        resolved_metrics["mlvu_gen_total"] = np.mean([resolved_metrics["sub_scene_total"], resolved_metrics["summary_total"]])
        return resolved_metrics


class LVBenchEval(PredictionsEvaluator):
    TASK_TYPES: ClassVar[List[str]] = [
        'reasoning', 'temporal grounding', 'event understanding',
        'summarization', 'key information retrieval', 'entity recognition']

    n_to_log: Optional[int] = None

    def eval_multi_choice(self, gold_i, pred_i):
        return gold_i.lower() == pred_i.lower()[:len(gold_i)] or gold_i.lower() == pred_i.lower()[-len(gold_i):]

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        predictions_text = predictions["predictions_text"]
        score_lists = defaultdict(list)

        for ex_ix, pred_seq in enumerate(predictions_text):
            metadata = metadatas[ex_ix]
            pred = pred_seq.strip()

            pred = pred.lower()
            pred = pred.strip().lstrip()  # deal with " B. ped"

            answer = metadata["answer"].lower().strip().lstrip()  # match "B." to even "B)" or "B"
            answer = answer[0]

            # Limitation - might match even if pred is "A ball is seen" and GT is A.
            score = pred.startswith(answer)

            for qtype in metadata["qtype"]:
                score_lists[qtype].append(score)
            score_lists["all"].append(score)

        out = {}
        for task_type in self.TASK_TYPES:
            out[f"all_{task_type}"] = global_mean(score_lists[f"{task_type}"])
        out["all"] = global_mean(score_lists["all"])

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, tokenizer, metadatas, predictions, score_lists["all"]
            )
        return out


class LongVideoBenchEval(PredictionsEvaluator):
    DURATIONS: ClassVar[List[int]] = [15, 60, 600, 3600]
    TASK_TYPES: ClassVar[List[str]] = [
        'E2O', 'E3E', 'O2E', 'O3O', 'S2A', 'S2E', 'S2O', 'SAA', 'SOS', 'SSS',
        'T2A', 'T2E', 'T2O', 'T3E', 'T3O', 'TAA', 'TOS'
    ]

    n_to_log: Optional[int] = None

    def parse_multi_choice_response(self, response, all_choices, index2ans):
        """
        Changed from MMMU-style complex parsing into simple parsing.
        Fixed to avoid 'D. A book' be parsed as A.
        Same as original LongVideoBench paper (from author Haoning Wu), if parsing failed, it will assign a random choice to model.
        """
        s = response.strip()
        answer_prefixes = [
            "The best answer is",
            "The correct answer is",
            "The answer is",
            "The answer",
            "The best option is",
            "The correct option is",
            "Best answer:",
            "Best option:",
        ]
        for answer_prefix in answer_prefixes:
            s = s.replace(answer_prefix, "")

        if len(s.split()) > 10 and not re.search("[ABCDE]", s):
            return random.choice(all_choices)

        matches = re.search(r"[ABCDE]", s)
        if matches is None:
            return random.choice(all_choices)
        return matches[0]

    def eval_multi_choice(self, gold_i, pred_i):
        correct = False
        # only they are exactly the same, we consider it as correct
        if isinstance(gold_i, list):
            for answer in gold_i:
                if answer == pred_i:
                    correct = True
                    break
        else:  # gold_i is a string
            if gold_i == pred_i:
                correct = True
        return correct

    def get_multi_choice_info(self, options):
        """
        Given the list of options for multiple choice question
        Return the index2ans and all_choices
        https://github.com/MMMU-Benchmark/MMMU/blob/51ce7f3e829c16bb44bc5445782686b4c3508794/eval/data_utils.py#L54
        """

        start_chr = "A"
        all_choices = []
        index2ans = {}
        for i, option in enumerate(options):
            index2ans[chr(ord(start_chr) + i)] = option
            all_choices.append(chr(ord(start_chr) + i))

        return index2ans, all_choices

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        predictions_text = predictions["predictions_text"]
        vocab = tokenizer
        score_lists = defaultdict(list)

        for ex_ix, pred_seq in enumerate(predictions_text):
            metadata = metadatas[ex_ix]
            pred = pred_seq.strip()
            index2ans, all_choices = self.get_multi_choice_info(metadata["options"])

            parsed_pred = self.parse_multi_choice_response(pred, all_choices, index2ans)
            score = self.eval_multi_choice(metadata["answer"], parsed_pred)

            duration_group = metadata["duration_group"]
            task_type = metadata["question_category"]
            score_lists[f"duration_{duration_group}"].append(score)
            score_lists["all"].append(score)
            score_lists[f"all_{task_type}"].append(score)
            if "sample_difficulty" in metadata:
                score_lists[f"duration_{duration_group}_{metadata['sample_difficulty']}"].append(score)
                score_lists[f"all_{metadata['sample_difficulty']}"].append(score)

        out = {}
        for k in self.DURATIONS:
            out[f"duration_{k}"] = global_mean(score_lists[f"duration_{k}"])
        out["all"] = global_mean(score_lists["all"])
        for task_type in self.TASK_TYPES:
            out[f"all_{task_type}"] = global_mean(score_lists[f"all_{task_type}"])
        if "sample_difficulty" in metadatas[0]:
            for k in self.DURATIONS:
                out[f"duration_{k}_easy"] = global_mean(score_lists[f"duration_{k}_easy"])
                out[f"duration_{k}_medium"] = global_mean(score_lists[f"duration_{k}_medium"])
                out[f"duration_{k}_hard"] = global_mean(score_lists[f"duration_{k}_hard"])
        out["all_easy"] = global_mean(score_lists["all_easy"])
        out["all_medium"] = global_mean(score_lists["all_medium"])
        out["all_hard"] = global_mean(score_lists["all_hard"])

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, score_lists["all"]
            )
        return out


class VixMoCaptionEval(PredictionsEvaluator):
    CATEGORIES: ClassVar = [
        "Action",
        "Attribute",
        "Camera",
        "Causation/Purpose",
        "Emotion/Affect",
        "Event",
        "Gesture",
        "Identity",
        "Lighting/Weather",
        "Location",
        "Motion/Trajectory",
        "OCR",
        "Object",
        "Pose",
        "Quantity/Number",
        "Relation",
        "Scene/Context",
        "State/Condition",
    ]

    n_to_log: Optional[int] = None
    log_statements: bool = False
    version: str = 'v1'

    def eval_v1(self, item_list):
        scores_lists = {"recall_w_gemini": [], "consistency_w_gemini": [], "recall_wo_gemini": [], "consistency_wo_gemini": []}
        category_recall_w_gemini = {c: [] for c in self.CATEGORIES}
        category_consistency_w_gemini = {c: [] for c in self.CATEGORIES}
        category_recall_wo_gemini = {c: [] for c in self.CATEGORIES}
        category_consistency_wo_gemini = {c: [] for c in self.CATEGORIES}
        scores = []
        n_threads: int = 32 // get_local_world_size()

        barrier()
        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            futures = {
                executor.submit(eval_vixmo_caption, item[0], item[1], item[2], item[3]): item
                for item in item_list
            }

            for future in tqdm(as_completed(futures),
                               total=len(futures)):
                scores_dict = future.result()
                if scores_dict is None:
                    continue

                scores_lists["recall_w_gemini"].append(scores_dict["recall_w_gemini"])
                scores_lists["consistency_w_gemini"].append(scores_dict["consistency_w_gemini"])
                scores_lists["recall_wo_gemini"].append(scores_dict["recall_wo_gemini"])
                scores_lists["consistency_wo_gemini"].append(scores_dict["consistency_wo_gemini"])

                for cate, r in scores_dict['category_recall_w_gemini'].items():
                    category_recall_w_gemini[cate].append(r)
                for cate, c in scores_dict['category_consistency_w_gemini'].items():
                    category_consistency_w_gemini[cate].append(c)
                for cate, r in scores_dict['category_recall_wo_gemini'].items():
                    category_recall_wo_gemini[cate].append(r)
                for cate, c in scores_dict['category_consistency_wo_gemini'].items():
                    category_consistency_wo_gemini[cate].append(c)

                score = {
                    "example_idx"          : scores_dict["example_idx"],
                    "recall_w_gemini"      : scores_dict["recall_w_gemini"],
                    "consistency_w_gemini" : scores_dict["consistency_w_gemini"],
                    "recall_wo_gemini"     : scores_dict["recall_wo_gemini"],
                    "consistency_wo_gemini": scores_dict["consistency_wo_gemini"],
                }
                if self.log_statements:
                    score["recall_statements_w_gemini"] = scores_dict["recall_statements_w_gemini"]
                    score["consistency_statements_w_gemini"] = scores_dict["consistency_statements_w_gemini"]
                    score["recall_statements_wo_gemini"] = scores_dict["recall_statements_wo_gemini"]
                    score["consistency_statements_wo_gemini"] = scores_dict["consistency_statements_wo_gemini"]
                scores.append(score)

        barrier()
        # reorder the scores to match the original order
        sorted_scores = sorted(scores, key=lambda x: x["example_idx"])

        out = {}
        out["recall_w_gemini"] = global_mean(scores_lists["recall_w_gemini"])
        out["consistency_w_gemini"] = global_mean(scores_lists["consistency_w_gemini"])
        out["recall_wo_gemini"] = global_mean(scores_lists["recall_wo_gemini"])
        out["consistency_wo_gemini"] = global_mean(scores_lists["consistency_wo_gemini"])

        for c in self.CATEGORIES:
            out[f"recall_w_gemini_{c}"] = global_mean(category_recall_w_gemini[c])
            out[f"consistency_w_gemini_{c}"] = global_mean(category_consistency_w_gemini[c])
            out[f"recall_wo_gemini_{c}"] = global_mean(category_recall_wo_gemini[c])
            out[f"consistency_wo_gemini_{c}"] = global_mean(category_consistency_wo_gemini[c])

        return out, sorted_scores

    def eval_v2(self, item_list):
        scores_lists = {"recall": [], "consistency": []}
        category_recall = {c: [] for c in self.CATEGORIES}
        category_consistency = {c: [] for c in self.CATEGORIES}
        scores = []
        n_threads: int = 32 // get_local_world_size()

        barrier()
        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            futures = {
                executor.submit(eval_vixmo_caption2, item[0], item[1], item[2], item[3]): item
                for item in item_list
            }

            for future in tqdm(as_completed(futures),
                               total=len(futures)):
                scores_dict = future.result()
                if scores_dict is None:
                    continue

                scores_lists["recall"].append(scores_dict["recall"])
                scores_lists["consistency"].append(scores_dict["consistency"])

                for cate, r in scores_dict['category_to_recall'].items():
                    category_recall[cate].append(r)
                for cate, c in scores_dict['category_to_consistency'].items():
                    category_consistency[cate].append(c)

                score = {
                    "example_idx"          : scores_dict["example_idx"],
                    "recall"      : scores_dict["recall"],
                    "consistency" : scores_dict["consistency"],
                }
                if self.log_statements:
                    score["recall_statements"] = scores_dict["recall_statements"]
                    score["consistency_statements"] = scores_dict["consistency_statements"]
                scores.append(score)

        barrier()
        # reorder the scores to match the original order
        sorted_scores = sorted(scores, key=lambda x: x["example_idx"])

        out = {}
        out["recall"] = global_mean(scores_lists["recall"])
        out["consistency"] = global_mean(scores_lists["consistency"])

        for c in self.CATEGORIES:
            out[f"recall_{c}"] = global_mean(category_recall[c])
            out[f"consistency_{c}"] = global_mean(category_consistency[c])

        return out, sorted_scores

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        predictions_text = predictions["predictions_text"]
        vocab = tokenizer
        item_list = []
        for ex_ix, pred_seq in enumerate(predictions_text):
            metadata = metadatas[ex_ix]
            pred = pred_seq.strip()
            data_tuple = (ex_ix, pred, metadata, get_openai_key())
            item_list.append(data_tuple)

        if self.version == 'v1':
            out, sorted_scores = self.eval_v1(item_list)
        else:
            out, sorted_scores = self.eval_v2(item_list)

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, sorted_scores
            )

        return out


class VideoObjectTrackingEval(PredictionsEvaluator):
    """
    Evaluator for video point tracking tasks using mask-based F1 validation.

    This evaluator processes model predictions for video point tracking and validates
    them against ground truth using segmentation masks. It uses the Hungarian algorithm
    for optimal point assignment and computes F1 scores based on mask overlap.

    Supported task name format:
        {dataset}_point_track_per_frame_fps_{fps}_sample_fps_{sampling_fps}

    Expected HF dataset path format:
        {VIDEO_DATA_HOME}/{dataset_name}_{point_type}_sample_fps_{sampling_fps}/

    Supported datasets: mevis, burst, ref-yt-vos, etc.
    """

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        new_tokens = predictions["predictions_text"]
        vocab = tokenizer

        # Segmentation dataset is already loaded during initialization

        scores = defaultdict(list)
        failed_videos = []

        for ex_ix, pred_seq in enumerate(new_tokens):
            metadata = metadatas[ex_ix]
            example_id = metadata['example_id']
            example_id = example_id.partition("=")[0] # Remove any suffix after '='
            if "image_size" in metadata:
                width, height = metadata["image_size"]
            else:
                width, height = metadata["w"], metadata["h"]

            # Get ground truth
            # Ex: [{'frame': 0, 'time': '00:00.00', 'points': {0: {'point': [1038.0, 377.0], 'occluded': False}}}]
            gt_video_points_trajectory = metadata['points']

            # Decode prediction to match GT format
            if isinstance(pred_seq, str):
                pred = pred_seq
            else:
                pred = vocab.decode(pred_seq[pred_seq >= 0]).strip()
            video_fps = metadata['video_fps'] # Used for converting time to frame index

            if "points" in predictions:  # points extracted from token indexing model
                model_points = predictions["points"][ex_ix]
                # Convert to trajectory format for evaluation
                grouped = defaultdict(dict) # {'obj_id': {'frame': frame_idx, 'point': [x, y], 'occluded': False}}
                for p in model_points:
                    point_id, time, x, y = int(p[0]), int(p[1]), p[2], p[3]
                    grouped[time][str(point_id)] = {'point': [x, y], 'occluded': False}
                pred_video_points_trajectory = [
                    {'frame': int(t * video_fps), 'time': t, 'points': grouped[t]}
                    for t in sorted(grouped)
                ]
            else:
                pred_video_points_trajectory = extract_trajectories(
                    pred, width, height, video_fps,
                    format='video_point_track_per_frame'
                )

            # try:
            # Evaluate video point tracking by checking if it's in mask.
            video_metrics = evaluate_video_point_tracking_with_hota(
                pred_video_points_trajectory,
                gt_video_points_trajectory,
                metadata,
            )
            # Add to score lists
            scores["precision"].append(video_metrics['precision'])
            scores["recall"].append(video_metrics['recall'])
            scores["f1"].append(video_metrics['f1'])

            # hota metrics
            scores['DetA'].append(video_metrics['DetA'])
            scores['AssA'].append(video_metrics['AssA'])
            scores['HOTA'].append(video_metrics['HOTA'])

            # Get by category scores if available
            if 'category' in metadata:
                category = metadata['category']
                scores[f'precision_{category}'].append(video_metrics['precision'])
                scores[f'recall_{category}'].append(video_metrics['recall'])
                scores[f'f1_{category}'].append(video_metrics['f1'])
                scores[f'DetA_{category}'].append(video_metrics['DetA'])
                scores[f'AssA_{category}'].append(video_metrics['AssA'])
                scores[f'HOTA_{category}'].append(video_metrics['HOTA'])

            # except Exception as e:
            #     failed_videos.append((example_id, str(e)))
            #     log.warning(f"Error evaluating {example_id}: {e}")

        # Compute aggregated metrics
        out = global_mean_dict(scores)
        if failed_videos:
            log.warning(f"Failed to evaluate {len(failed_videos)} videos: {[x[0] for x in failed_videos[:5]]}")

        # Add visualization if requested
        if self.n_to_log:
            per_example_scores = [{k: scores[k][i] if i < len(scores[k]) else 0.0
                                   for k in scores} for i in range(len(new_tokens))]
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, per_example_scores
            )

        return out


class MulSetEval(PredictionsEvaluator):
    TASKS: ClassVar = {
        "mask": "Occlusion Restoration",
        "distance": "Distance Comparison",
        "direction": "Azimuth Transfer",
    }

    n_to_log: Optional[int] = None


    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        new_tokens = predictions["predictions"]
        vocab = tokenizer

        scores = defaultdict(list)

        for ex_ix, pred_seq in enumerate(new_tokens):
            metadata = metadatas[ex_ix]
            if "answer" in metadata:
                answers = metadata["answer"]
            elif "answers" in metadata:
                answers = metadata["answers"]
            else:
                answers = None
            if isinstance(answers, str):
                answers = [answers]

            pred = vocab.decode(pred_seq[pred_seq >= 0]).strip()
            if "Answer:" in pred:
                pred = pred.split("Answer:")[1].strip()
                pred_long = pred
            elif "\n" in pred:
                preds = [" ".join(x.strip().split()) for x in pred.split("\n")]
                counts = Counter(preds)
                max_count = max(counts.values())
                pred = [x for x in preds if counts[x] == max_count][0]
            else:
                pred = " ".join(pred.strip().split())

            options = metadata["options"]
            answer = answers[0]
            score = muir_bench_mc(answer, pred, options)

            scores[self.TASKS[metadata["task"]]].append(score)
            scores["all"].append(score)

        out = {}
        for k in list(self.TASKS.values()):
            out[k] = global_mean(scores[k])
        out["all"] = global_mean(scores["all"])

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, scores["all"]
            )

        out["overall"] = np.mean([out[k] for k in list(self.TASKS.values())])
        return out


class Ego3dBenchEval(PredictionsEvaluator):
    NUMBER_CATEGORIES: ClassVar = [
        'Ego_Centric_Absolute_Distance',
        'Object_Centric_Absolute_Distance',
    ]
    MULTI_CHOICE_CATEGORIES: ClassVar = [
        'Ego_Centric_Absolute_Distance_MultiChoice',
        'Ego_Centric_Motion_Reasoning',
        'Ego_Centric_Relative_Distance',
        'Localization',
        'Object_Centric_Absolute_Distance_MultiChoice',
        'Object_Centric_Motion_Reasoning',
        'Object_Centric_Relative_Distance',
        'Travel_Time',
    ]

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        new_tokens = predictions["predictions"]
        vocab = tokenizer

        scores = defaultdict(list)

        for ex_ix, pred_seq in enumerate(new_tokens):
            metadata = metadatas[ex_ix]
            if "answer" in metadata:
                answers = metadata["answer"]
            elif "answers" in metadata:
                answers = metadata["answers"]
            else:
                answers = None
            if isinstance(answers, str):
                answers = [answers]

            pred = vocab.decode(pred_seq[pred_seq >= 0]).strip()
            if "Answer:" in pred:
                pred = pred.split("Answer:")[1].strip()
                pred_long = pred
            elif "\n" in pred:
                preds = [" ".join(x.strip().split()) for x in pred.split("\n")]
                counts = Counter(preds)
                max_count = max(counts.values())
                pred = [x for x in preds if counts[x] == max_count][0]
            else:
                pred = " ".join(pred.strip().split())

            task = metadata["task"]
            if task == "number":
                answer = answers[0]
            else:
                answer = string.ascii_uppercase[metadata["answer_idx"]]
            options = metadata.get("options", None)
            score = ego3d_bench_score(answer, pred, task, options)

            if task == "number" and score < 0:
                scores[f"{metadata['category']}_missing"].append(1)
                scores[f"all_missing"].append(1)

            else:
                scores[metadata["category"]].append(score)
                if task == "number":
                    assert metadata["category"] in self.NUMBER_CATEGORIES
                    scores["all_mse"].append(score)
                    scores["all"].append(score)
                else:
                    scores["all_acc"].append(score)
                    scores["all"].append(score)

        out = {}
        for k in list(self.NUMBER_CATEGORIES):
            out[f"{k}_MSE"] = global_mean(scores[k])
            out[f"{k}_MISSING"] = global_sum(scores[f"{k}_missing"])
        for k in list(self.MULTI_CHOICE_CATEGORIES):
            out[f"{k}_ACC"] = global_mean(scores[k])
        out["All_MSE"] = global_mean(scores["all_mse"])
        out["All_ACC"] = global_mean(scores["all_acc"])
        out["All_MISSING"] = global_sum(scores["all_missing"])

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, scores["all"]
            )

        for k in list(out.keys()):
            if "MSE" in k:
                out[k.replace("MSE", "RMSE")] = np.sqrt(out[k])
        return out


class VSIBenchEval(PredictionsEvaluator):
    MCA_QUESTION_TYPES: ClassVar = [
        "object_rel_direction_easy",
        "object_rel_direction_medium",
        "object_rel_direction_hard",
        "object_rel_distance",
        "route_planning",
        "obj_appearance_order",
    ]
    NA_QUESTION_TYPES: ClassVar = [
        "object_abs_distance",
        "object_counting",
        "object_size_estimation",
        "room_size_estimation",
    ]

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        vocab = tokenizer
        if "predictions" in predictions:
            # In-loop eval: decode token ids, exactly as before
            response_text = [
                vocab.decode(pred_seq[pred_seq >= 0])
                for pred_seq in predictions["predictions"]
            ]
        else:
            # API/vLLM eval scripts pass decoded text and no token ids
            response_text = predictions["predictions_text"]

        scores = defaultdict(list)

        for ex_ix, pred in enumerate(response_text):
            metadata = metadatas[ex_ix]
            if "answer" in metadata:
                answers = metadata["answer"]
            elif "answers" in metadata:
                answers = metadata["answers"]
            else:
                answers = None
            if isinstance(answers, str):
                answers = [answers]

            answer = answers[0]
            question_type = metadata["question_type"]
            if question_type in self.MCA_QUESTION_TYPES:
                pred = pred.strip()
                if "Answer:" in pred:
                    pred = pred.split("Answer:")[1].strip()
                elif "\n" in pred:
                    preds = [" ".join(x.strip().split()) for x in pred.split("\n")]
                    counts = Counter(preds)
                    max_count = max(counts.values())
                    pred = [x for x in preds if counts[x] == max_count][0]
                else:
                    pred = " ".join(pred.split())
                options = metadata["options"]
                letter = extract_answer_letter(pred, mc_max_letter(options))
                score = letter == answer if letter else muir_bench_mc(
                    answer, pred, options, fallback_to_random=False)
                scores[f"{question_type}_accuracy"].append(score)
            else:
                score = vsi_bench_na_score(pred, answer, question_type=question_type)
                scores[f"{question_type}_MRA"].append(score)
            scores["all"].append(score)

        out = {}
        for k in list(self.MCA_QUESTION_TYPES):
            out[f"{k}_accuracy"] = global_mean(scores[f"{k}_accuracy"])
        for k in list(self.NA_QUESTION_TYPES):
            out[f"{k}_MRA"] = global_mean(scores[f"{k}_MRA"])

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, scores["all"]
            )

        out["object_rel_direction_accuracy"] = sum(
            [
                out[f"{k}_accuracy"]
                for k in [
                "object_rel_direction_easy",
                "object_rel_direction_medium",
                "object_rel_direction_hard",
            ]
            ]
        ) / 3.
        acc_types = [
            "object_rel_direction",
            "object_rel_distance",
            "route_planning",
            "obj_appearance_order",
        ]
        overall = [
            out[f"{k}_MRA"]
            for k in self.NA_QUESTION_TYPES
        ]
        overall += [
            out[f"{k}_accuracy"]
            for k in acc_types
        ]
        out["overall"] = np.mean(overall)
        out["vsi_scorer_version"] = VSI_SCORER_VERSION
        return out


class MuirBenchEval(PredictionsEvaluator):
    TASKS: ClassVar = [
        'Action Understanding',
        'Attribute Similarity',
        'Cartoon Understanding',
        'Counting',
        'Diagram Understanding',
        'Difference Spotting',
        'Geographic Understanding',
        'Image-Text Matching',
        'Ordering',
        'Scene Understanding',
        'Visual Grounding',
        'Visual Retrieval'
    ]

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        response_text = predictions["predictions_text"]
        vocab = tokenizer
        scores = defaultdict(list)

        for ex_ix, pred in enumerate(response_text):
            metadata = metadatas[ex_ix]

            pred = pred.strip()
            if "Answer:" in pred:
                pred = pred.split("Answer:")[1].strip()
                pred_long = pred
            elif "\n" in pred:
                preds = [" ".join(x.strip().split()) for x in pred.split("\n")]
                counts = Counter(preds)
                max_count = max(counts.values())
                pred = [x for x in preds if counts[x] == max_count][0]
            else:
                pred = " ".join(pred.strip().split())

            options = metadata["options"]
            answer = string.ascii_uppercase[metadata["answer_idx"]]
            score = muir_bench_mc(answer, pred, options)

            task = metadata["task"]
            assert task in self.TASKS, f"Unexpected task: {task}"

            scores[task].append(score)
            scores["all"].append(score)

        out = {}
        for k in self.TASKS:
            out[k] = global_mean(scores[k])
        out["all"] = global_mean(scores["all"])

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, scores["all"]
            )
        return out


class BLINKEval(PredictionsEvaluator):
    TASKS: ClassVar = [
        'Art Style',
        'Counting',
        'Forensic Detection',
        'Functional Correspondence',
        'IQ Test',
        'Jigsaw',
        'Multi-view Reasoning',
        'Object Localization',
        'Relative Depth',
        'Relative Reflectance',
        'Semantic Correspondence',
        'Spatial Relation',
        'Visual Correspondence',
        'Visual Similarity'
    ]

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        response_text = predictions["predictions_text"]
        vocab = tokenizer
        scores = defaultdict(list)

        for ex_ix, pred in enumerate(response_text):
            metadata = metadatas[ex_ix]

            pred = pred.strip()
            if "Answer:" in pred:
                pred = pred.split("Answer:")[1].strip()
                pred_long = pred
            elif "\n" in pred:
                preds = [" ".join(x.strip().split()) for x in pred.split("\n")]
                counts = Counter(preds)
                max_count = max(counts.values())
                pred = [x for x in preds if counts[x] == max_count][0]
            else:
                pred = " ".join(pred.strip().split())

            options = metadata["options"]
            answer = string.ascii_uppercase[metadata["answer_idx"]]
            score = muir_bench_mc(answer, pred, options)

            task = metadata["sub_task"]
            assert task in self.TASKS, f"Unexpected task: {task}"

            scores[task].append(score)
            scores["all"].append(score)

        out = {}
        for k in self.TASKS:
            out[k] = global_mean(scores[k])
        out["all"] = global_mean(scores["all"])

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, scores["all"]
            )
        return out


class MMSIBenchEval(PredictionsEvaluator):
    TASKS: ClassVar = [
        'Attribute (Appr.)',
        'Attribute (Meas.)',
        'MSR',
        'Motion (Cam.)',
        'Motion (Obj.)',
        'Positional Relationship (Cam.–Cam.)',
        'Positional Relationship (Cam.–Obj.)',
        'Positional Relationship (Cam.–Reg.)',
        'Positional Relationship (Obj.–Obj.)',
        'Positional Relationship (Obj.–Reg.)',
        'Positional Relationship (Reg.–Reg.)',
    ]

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        response_text = predictions["predictions_text"]
        vocab = tokenizer
        scores = defaultdict(list)
        fallbacks = []

        for ex_ix, pred in enumerate(response_text):
            metadata = metadatas[ex_ix]

            pred = pred.strip()
            if "Answer:" in pred:
                pred = pred.split("Answer:")[1].strip()
                pred_long = pred
            elif "\n" in pred:
                preds = [" ".join(x.strip().split()) for x in pred.split("\n")]
                counts = Counter(preds)
                max_count = max(counts.values())
                pred = [x for x in preds if counts[x] == max_count][0]
            else:
                pred = " ".join(pred.strip().split())

            options = metadata["options"]
            answer = string.ascii_uppercase[metadata["answer_idx"]]
            letter = extract_answer_letter(pred, mc_max_letter(options))
            from olmo.eval.vqa import muir_bench_get_multi_choice_info, muir_bench_parse_multi_choice_response
            from olmo.eval.reproducible_mc import fallback_choice
            if not letter:
                index2ans, choices = muir_bench_get_multi_choice_info(options)
                letter = muir_bench_parse_multi_choice_response(pred, choices, index2ans, False)
            used_fallback = letter == "N/A"
            if used_fallback:
                letter = fallback_choice(list(string.ascii_uppercase[:len(options)]), metadata, "mmsi_bench")
            fallbacks.append(float(used_fallback))
            score = letter == answer

            task = metadata["question_type"]
            assert task in self.TASKS, f"Unexpected task: {task}"

            scores[task].append(score)
            scores["all"].append(score)

        out = {}
        for k in self.TASKS:
            out[k] = global_mean(scores[k])
        out["all"] = global_mean(scores["all"])
        from olmo.eval.reproducible_mc import FALLBACK_VERSION, FALLBACK_SEED
        out["fallback_count"] = global_sum(fallbacks)
        out["fallback_rate"] = global_mean(fallbacks)
        out["fallback_version"] = FALLBACK_VERSION
        out["fallback_seed"] = FALLBACK_SEED

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, scores["all"]
            )
        return out


class MMIUEval(PredictionsEvaluator):
    RELATIONSHIPS: ClassVar = [
        '2D-spatial',
        '3D-spatial',
        'Continuous-temporal',
        'Discrete-temporal',
        'High-level-obj-semantic',
        'High-level-sub-semantic',
        'Low-level-semantic',
    ]
    NIMAGES: ClassVar = [
        "num_images<=10",
        "num_images<=20",
        "num_images>20",
    ]

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        new_tokens = predictions["predictions"]
        vocab = tokenizer
        scores = defaultdict(list)

        for ex_ix, pred_seq in enumerate(new_tokens):
            metadata = metadatas[ex_ix]
            pred = vocab.decode(pred_seq[pred_seq >= 0]).strip()
            if "Answer:" in pred:
                pred = pred.split("Answer:")[1].strip()
                pred_long = pred
            elif "\n" in pred:
                preds = [" ".join(x.strip().split()) for x in pred.split("\n")]
                counts = Counter(preds)
                max_count = max(counts.values())
                pred = [x for x in preds if counts[x] == max_count][0]
            else:
                pred = " ".join(pred.strip().split())

            options = metadata["options"]
            answer = metadata["answer"]
            # answer = string.ascii_uppercase[metadata["answer_idx"]]
            score = muir_bench_mc(answer, pred, options)

            scores[metadata["relationship"]].append(score)

            nimages = metadata["num_images"]
            if nimages <= 10:
                scores["num_images<=10"].append(score)
            elif nimages <= 20:
                scores["num_images<=20"].append(score)
            else:
                scores["num_images>20"].append(score)
            scores["all"].append(score)

        out = global_mean_dict({
            k: scores[k] for k in (self.RELATIONSHIPS + self.NIMAGES + ["all"])
        })
        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, scores["all"]
            )
        return out


class VixMoPointCountEval(PredictionsEvaluator):
    SUBSETS: ClassVar = ["object", "animal", "action/event"]

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        responses = predictions["predictions_text"]
        vocab = tokenizer
        all_scores = defaultdict(list)
        per_category_scores = defaultdict(list)
        gt_counts_per_device = []

        # per_subset_accuracy = {subset: [] for subset in self.SUBSETS}
        per_subset_accuracy = defaultdict(list)
        for ex_ix, pred_seq in enumerate(responses):
            metadata = metadatas[ex_ix]

            pred_int = None
            original_pred = pred_seq.strip()
            pred = original_pred.lower().rstrip(".").strip()

            try:
                pred_int = int(pred)
            except Exception:
                pred_int = None

                # Parse out the int for point and count data
                try:
                    pattern = r'(?:a total of|the total number(?:\s+of\s+.+?)?\s+is:)\s*(\d+)\.?'
                    match = re.search(pattern, pred, re.IGNORECASE)
                    if match:
                        pred_int = int(match.group(1))
                except Exception as e:
                    logging.warning(f"Failed extracting pred_int from {pred} with error - {e}")

                if pred_int is None:
                    match = re.match(".*\bnone\b.*", pred)
                    if match:
                        pred_int = 0

            gt = None
            try:
                gt = int(metadata["count"])
            except Exception as e:
                logging.warning(f"Failed extracting gt count with error - {e}")
                continue

            if pred_int is None:
                correct, close, valid, over_count = 0, 0, False, False
            else:
                correct = gt == pred_int
                margin = 1 + math.floor(0.05 * gt)
                close = abs(gt - pred_int) <= margin
                valid = True
                over_count = (pred_int > 10) and (gt == 0 or (pred_int / gt) > 2.0)
            all_scores["close"].append(close)
            all_scores["valid"].append(valid)
            all_scores["correct"].append(correct)
            all_scores["over_count"].append(over_count)
            per_category_scores[int(gt)].append(correct)
            gt_counts_per_device.append(int(gt))
            per_subset_accuracy[metadata["subset"]].append(correct)

        num_examples_per_device = torch.tensor(len(responses), dtype=torch.int32, device=torch.device("cuda"))
        num_examples = torch.zeros(get_world_size(), dtype=torch.int32, device=torch.device("cuda"))
        dist.all_gather_into_tensor(num_examples, num_examples_per_device)
        max_num_examples = num_examples.detach().cpu().max().item()
        gt_counts_per_device = torch.tensor(gt_counts_per_device, dtype=torch.int32, device=torch.device("cuda"))
        gt_counts_per_device = torch.cat(
            [gt_counts_per_device, torch.full((max_num_examples - len(responses),), -1, dtype=torch.int32, device=torch.device("cuda"))],
            dim=0,
        )
        gt_counts = torch.zeros(get_world_size() * max_num_examples, dtype=torch.int32, device=torch.device("cuda"))
        dist.all_gather_into_tensor(gt_counts, gt_counts_per_device)
        gt_counts = gt_counts.detach().cpu().numpy()
        gt_counts = np.sort(np.unique(gt_counts[gt_counts >= 0]))

        out = global_mean_dict(all_scores)

        max_cnt = max(gt_counts)
        bins = [0, 5, 10, 15, 20, 25]
        for i in range(len(bins)):
            bin_lower = bins[i]
            if i == len(bins) - 1:
                bin_upper = max_cnt + 1
            else:
                bin_upper = bins[i+1]
            all_scores_in_bin = []
            for j in range(bin_lower, bin_upper):
                if j in per_category_scores:
                    bin_scores = per_category_scores[j]
                    all_scores_in_bin.extend(bin_scores)
            out[f"correct_{bin_lower}_{bin_upper}"] = global_mean(all_scores_in_bin)

        for subset in self.SUBSETS:
            out[f"acc_{subset}"] = global_mean(per_subset_accuracy[subset])

        if self.n_to_log:
            per_example_scores = [{k: all_scores[k][i] for k in all_scores} for i in range(len(responses))]
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, per_example_scores,
            )

        counting_scores = {k: out[k] for
                           k in list(out.keys()) if k.startswith("correct_")}
        out["per_category_average"] = np.mean(list(counting_scores.values()))
        return out


def is_point_in_tublet(point: Tuple[float, float, float], mask: Dict[float, np.ndarray]) -> bool:
    """
    Check if the point (t, x, y) is within the region defined by the boolean mask.

    Parameters:
    - point (tuple of floats): (t, x, y) coordinates of the point
    - mask (Dict[float, np.ndarray]): Dictionary of boolean masks for each time step
    """
    t, x, y = point
    if t not in mask:
        return False
    return is_point_in_region((x, y), mask[t])


def compute_precision_tublet(row_ind: np.ndarray, col_ind: np.ndarray, preds: np.ndarray, masks_list: List[Dict[float, np.ndarray]]):
    cnt = 0
    for i, j in zip(row_ind, col_ind):
        if is_point_in_tublet(preds[i], masks_list[j]):
            cnt += 1
    return cnt / len(preds)


def compute_recall_tublet(row_ind: np.ndarray, col_ind: np.ndarray, preds: np.ndarray, masks_list: List[Dict[float, np.ndarray]]):
    cnt = 0
    for i, j in zip(row_ind, col_ind):
        if is_point_in_tublet(preds[i], masks_list[j]):
            cnt += 1
    return cnt / len(masks_list)


class VixMoPointEval(PredictionsEvaluator):

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        response_text = predictions["predictions_text"]
        vocab = tokenizer
        scores = defaultdict(list)
        all_pred_triplets = []
        all_gt_triplets = []
        for ex_ix, pred in enumerate(response_text):
            metadata = metadatas[ex_ix]
            gt_abs_triplets = metadata["gt_abs_triplets"]
            gt_abs_masks = metadata["gt_abs_masks"]
            video_duration = metadata["video_duration"]
            video_h, video_w = metadata["video_height"], metadata["video_width"]
            if "points" in predictions:
                pred_abs_triplets = predictions["points"][ex_ix]
                if len(pred_abs_triplets):  # Strip instance ids
                    pred_abs_triplets = np.array(pred_abs_triplets)[:, -3:]
            else:
                if isinstance(pred, str):
                    pred_abs_triplets = extract_multi_image_points(pred, image_w=video_w, image_h=video_h)
                else:
                    assert isinstance(pred, list), f"Unexpected prediction format: {type(pred)}\n{pred}"
                    pred_abs_triplets = pred

            if len(gt_abs_triplets) == 0:
                precision = recall = f1 = float(len(pred_abs_triplets) == 0)
                gt_points = None
            elif len(pred_abs_triplets) == 0:
                precision = recall = f1 = 0.0
            else:
                gt_norm_triplets = normalize_timestamps_and_points(
                    gt_abs_triplets,
                    video_duration=video_duration,
                    video_h=video_h,
                    video_w=video_w,
                    upper_bound=100,
                    num_decimals=1
                )
                pred_norm_triplets = normalize_timestamps_and_points(
                    pred_abs_triplets,
                    video_duration=video_duration,
                    video_h=video_h,
                    video_w=video_w,
                    upper_bound=100,
                    num_decimals=1
                )
                precisions, recalls, f1s = [], [], []
                # bipartite matching with normalized t, x, y coordinates
                dists = cdist(pred_norm_triplets, gt_norm_triplets)
                row_ind, col_ind = linear_sum_assignment(dists)
                # compute precision, recall, f1 with absolute coordinates and gt masks
                precision = compute_precision_tublet(row_ind, col_ind, pred_abs_triplets, gt_abs_masks)
                recall = compute_recall_tublet(row_ind, col_ind, pred_abs_triplets, gt_abs_masks)
                f1 = f1_score(precision, recall)

                precisions.append(precision)
                recalls.append(recall)
                f1s.append(f1)

            scores["precision"].append(precision)
            scores["recall"].append(recall)
            scores["f1"].append(f1)
            scores["valid"].append(len(pred_abs_triplets) > 0)

            all_pred_triplets.append(pred_abs_triplets)
            all_gt_triplets.append(gt_abs_triplets)

        out = global_mean_dict(scores)
        if self.n_to_log:
            per_example_scores = [{k: scores[k][i] for k in scores} for i in range(len(response_text))]
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, per_example_scores,
                pred_times_and_points=all_pred_triplets,
                gt_times_and_points=all_gt_triplets,
            )
        return out


class PointBenchEval(PredictionsEvaluator):
    CATEGORIES: ClassVar = ["affordable", "counting", "reasoning", "spatial", "steerable"]

    @staticmethod
    def is_point_in_mask(x, y, mask, img_width, img_height):
        """Check if a point is inside the mask."""
        # Unpack point (x, y format in pixel coordinates)
        pixel_x = int(x)
        pixel_y = int(y)
        if pixel_y < 0 or pixel_y >= img_height or pixel_x < 0 or pixel_x >= img_width:
            return False
        if pixel_y >= mask.shape[0] or pixel_x >= mask.shape[1]:
            # In case the mask has a different shape then the image, which seems to be due
            # to an error in PointBench masks
            return False
        return mask[pixel_y, pixel_x]

    n_to_log: Optional[int] = None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        scores = []
        category_scores = {cat: [] for cat in self.CATEGORIES}
        for ix, metadata in enumerate(metadatas):
            mask = metadata["mask"]
            image_w, image_h = metadata["image_size"]
            if "points" in predictions:
                points = predictions["points"][ix]
                if len(points) > 0:
                    points = np.array(points)[:, -2:]  # strip instance id and image id
            else:
                raise NotImplementedError()
            if len(points) == 0:
                points_in_mask = False
            else:
                mask_h, mask_w = mask.shape[:2]
                if mask_h != image_h or mask_w != image_w:
                    logging.warning(f"Mask and image have different shapes: {(mask_w, mask_h)} {(image_w, image_h)}")
                points_in_mask = True
                for x, y in points:
                    if not self.is_point_in_mask(x, y, mask, image_w, image_h):
                        points_in_mask = False
                        break
            scores.append(points_in_mask)
            category_scores[metadata["category"]].append(points_in_mask)
        out = global_mean_dict(category_scores)
        out["average"] = np.mean([out[k] for k in self.CATEGORIES])
        return out


class PointCloseEval(PredictionsEvaluator):
    """
    Evaluates points (image or video) based on how close they are to the ground truth.
    This is not ideal but avoids the needs for segmentation masks
    """

    n_to_log: Optional[int] = None
    thresh_factor: int = 15
    time_factor: float = 0.5
    min_thresh: int = 14

    def eval_points(self, gt_points, model_points, image_size, time_factor):
        scores = dict()
        distances = None
        if len(gt_points) == 0:
            if len(model_points) == 0:
                p, r = 1, 1
            else:
                p, r = 0, 0
        elif len(model_points) == 0:
            p, r = 0, 0
        else:
            model_points = np.asarray(model_points)
            gt_points = np.asarray(gt_points)
            if model_points.shape[-1] == 3:
                # Image points evaluation
                correct_points = 0
                all_dists = []
                for i, (w, h) in enumerate(image_size):
                    thresh = max(math.sqrt(w*h)/self.thresh_factor, self.min_thresh)
                    if gt_points.shape[-1] == 3:
                        img_gt = gt_points[gt_points[:, 0] == i, 1:]
                    else:
                        # Allow just [x, y] ground truth for single-image evaluations
                        assert i == 0
                        img_gt = gt_points
                    img_model = model_points[model_points[:, 0] == i, 1:]
                    if len(img_gt) != 0 and len(img_model) != 0:
                        dists = cdist(img_gt, img_model)
                        row_ind, col_ind = linear_sum_assignment(dists)
                        distances = dists[row_ind, col_ind]
                        all_dists.append(distances)
                        correct_points += (distances < thresh).sum()
            else:
                image_w, image_h = image_size
                thresh = max(math.sqrt(image_w*image_h)/self.thresh_factor, self.min_thresh)
                dists = cdist(gt_points[:, -2:], model_points[:, -2:])
                # abs: a point predicted too late is as wrong as one predicted too early
                time_delta = np.abs(gt_points[:, None, -3] - model_points[None, :, -3])
                if time_factor is not None:
                    far_in_time = time_delta > time_factor
                    dists = np.where(far_in_time, 10000, dists,)
                row_ind, col_ind = linear_sum_assignment(dists)
                distances = dists[row_ind, col_ind]
                if np.any(distances < 10000):
                    scores["dist"] = np.mean(distances[distances < 10000])
                correct_points = (distances < thresh).sum()
            p = correct_points / len(gt_points)
            r = correct_points / len(model_points)
        scores["recall"] = r
        scores["precision"] = p
        scores["f1"] = 0 if p == 0 else 2*p*r/(p+r)
        return scores

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        scores = defaultdict(list)
        scores["dist"] = []
        scores["dist-notime"] = []
        for ix, (metadata, message) in enumerate(zip(metadatas, predictions["messages"])):
            is_video, is_multi_image = False, False
            if "image_size" in metadata:
                is_video = "timestamps" in metadata
                image_size = metadata["image_size"]
            else:
                is_multi_image = True
                image_size = metadata["image_group_size"]

            # Model points
            if is_video:
                points = [x.coordinates for x in message.multi_modal if isinstance(x, VideoPoints)]
                if len(points) > 0:
                    model_points = np.concatenate(points, axis=0)
                else:
                    model_points = np.zeros([0, 4], dtype=np.float64)
            else:
                points = [x.coordinates for x in message.multi_modal if isinstance(x, Points)]
                if len(points) > 0:
                    model_points = np.concatenate(points, axis=0)
                else:
                    model_points = np.zeros([0, 3], dtype=np.float64)

            # Ground truth points points
            if is_video:
                if "gt_normalized_point_array" in metadata:
                    gt_points = np.array(metadata["gt_normalized_point_array"])
                    if len(gt_points) > 0:
                        gt_points[:, 1] *= image_size[0]/100.0
                        gt_points[:, 2] *= image_size[1]/100.0
                elif "gt_point_array" in metadata:
                    gt_points = metadata["gt_point_array"]
                elif "timestamps" in metadata and "points" in metadata:
                    gt_points = []
                    for ts, ts_points in zip(metadata["timestamps"], metadata["points"]):
                        for pts in ts_points:
                            gt_points.append((ts, image_size[0]*pts["x"]/100, image_size[1]*pts["y"]/100))
                    if len(gt_points):
                        gt_points = np.array(gt_points)
                else:
                    raise ValueError()
            else:
                gt_points = metadata["points"]
                if is_multi_image and "point_scale" in metadata and len(gt_points) > 0:
                    # Ground truth points are scaled, not pixel coordinates
                    ix = [x[0] for x in gt_points]
                    xy = np.clip(np.array(gt_points)[:, 1:] / metadata["point_scale"], 0, 1)
                    xy = xy * np.array(image_size)[ix]
                    gt_points = [(i, x, y) for i, (x, y) in zip(ix, xy.tolist())]

            results = self.eval_points(gt_points, model_points, image_size, self.time_factor)
            results["count_correct"] = len(model_points) == len(gt_points)
            results["over_count"] = (len(model_points) >= 10) and len(model_points) > (len(gt_points)*2.0)

            for k, v in results.items():
                scores[k].append(v)
            if is_video:
                results = self.eval_points(gt_points, model_points, image_size, None)
                for k, v in results.items():
                    scores[k+"-notime"].append(v)
        return global_mean_dict(scores)


class ScreenSpotEvaluator(PredictionsEvaluator):
    kinds: ClassVar = ("desktop", "web", "mobile")
    types: ClassVar = ["icon", "text"]

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        scores = {
            "zero_points": [],
            "multiple_points": []
        }
        for k in self.kinds:
            scores[k] = []
            for t in self.types:
                scores[f"{k}-{t}"] = []
        for ix, (metadata, model_points) in enumerate(zip(metadatas, predictions["points"])):
            if len(model_points) > 0:
                model_points = np.array(model_points)[:, -2:]  # remove example ids
            scores["zero_points"].append(len(model_points) == 0)
            scores["multiple_points"].append(len(model_points) > 1)
            if len(model_points) == 0:
                acc = 0
            else:
                x, y = model_points[0]
                bbox = metadata["bbox"]
                bbox = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
                acc = (bbox[0] <= x <= bbox[2]) and (bbox[1] <= y <= bbox[3])
            scores[f"{metadata['kind']}"].append(acc)
            scores[f"{metadata['kind']}-{metadata['data_type']}"].append(acc)
        out = global_mean_dict(scores)
        out["average"] = np.mean([out[k] for k in ["desktop", "mobile", "web"]])
        return out


class ScreenSpotProEvaluator(PredictionsEvaluator):
    CATEGORIES: ClassVar = {
        "Creative": [
            "blender",
            "davinci",
            "fruitloops",
            "illustrator",
            "photoshop",
            "premiere",
            "unreal_engine"
        ],
        "Office": [
            "excel",
            "powerpoint",
            "word"
        ],
        "Dev": [
            "android_studio",
            "pycharm",
            "quartus",
            "vmware",
            "vscode"
        ],
        "CAD": [
            "autocad",
            "inventor",
            "solidworks",
            "vivado"
        ],
        "Scientific": [
            "eviews",
            "matlab",
            "origin",
            "stata"
        ],
        "OS": [
            "linux_common",
            "macos_common",
            "windows_common"
        ]
    }

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        response_text = predictions["predictions_text"]
        scores = {
            "overall": [],
            "zero_points": [],
            "multiple_points": []
        }
        for cat, subcats in self.CATEGORIES.items():
            scores[cat] = []
            for subcat in subcats:
                scores[f"{cat}-{subcat}"] = []
        for ix, (metadata, response) in enumerate(zip(metadatas, response_text)):
            if "points" in predictions:
                model_points = predictions["points"][ix]
                if len(model_points) > 0:
                    model_points = np.array(model_points)[:, -2:]
            else:
                model_points = extract_image_points(response, *metadata["image_size"])
            scores["zero_points"].append(len(model_points) == 0)
            scores["multiple_points"].append(len(model_points) > 1)
            if len(model_points) == 0:
                acc = 0
            else:
                x, y = model_points[0]
                bbox = metadata["bbox"]
                acc = (bbox[0] <= x <= bbox[2]) and (bbox[1] <= y <= bbox[3])
            scores[f"{metadata['group']}-{metadata['application']}"].append(acc)
            scores[f"{metadata['group']}"].append(acc)
            scores[f"overall"].append(acc)
        return global_mean_dict(scores)


class OsWorldGEvaluator(PredictionsEvaluator):

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        response_text = predictions["predictions_text"]
        scores = {
            "overall": [],
            "zero_points": [],
            "multiple_points": []
        }
        for ix, (metadata, response) in enumerate(zip(metadatas, response_text)):
            if "points" in predictions:
                model_points = predictions["points"][ix]
                if len(model_points) > 0:
                    model_points = np.array(model_points)[:, -2:]
            else:
                model_points = extract_image_points(response, *metadata["image_size"])
            scores["zero_points"].append(len(model_points) == 0)
            scores["multiple_points"].append(len(model_points) > 1)
            if len(model_points) == 0:
                acc = 0
            else:
                x, y = model_points[0]
                bbox = metadata["box_coordinates"]
                bbox = [bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]]
                acc = (bbox[0] <= x <= bbox[2]) and (bbox[1] <= y <= bbox[3])
            scores[f"overall"].append(acc)
        return global_mean_dict(scores)


class SegmentationPointingScorer(BaseConfig):
    pbar: bool = dataclasses.field(default=False, repr=False)
    n_processes: int = dataclasses.field(default=1, repr=False)

    @staticmethod
    def _score_example_arg(_args):
        return SegmentationPointingScorer._score_example(*_args)

    @staticmethod
    def _score_example(points, annotations: List[List[np.ndarray]], return_details: bool = False):
        if len(points) > 0:
            # Strip object id or image_index if present
            points = np.array(points)[:, -2:]
        count = max(len(x) for x in annotations)
        max_pr, max_rec, max_f1 = 0, 0, 0
        best = None
        one_pixel_masks = None
        for anno_ix, masks in enumerate(annotations):
            matched = np.zeros(len(points), dtype=bool)
            assigned_gt = np.full(len(points), -1, dtype=np.int64)
            distances = None
            if len(masks) == 0:
                if len(points) == 0:
                    pr, rec = 1, 1
                else:
                    pr, rec = 0, 0
            elif len(points) == 0:
                pr, rec = 0, 0
            else:
                rounded_points = np.round(points)
                n_gt = len(masks)
                if isinstance(masks[0], np.ndarray):
                    stacked_masks = np.stack(masks, -1)
                    mask_h, mask_w = stacked_masks.shape[:2]
                    rounded_points = rounded_points.astype(np.int64)
                    rounded_points = np.minimum(rounded_points, np.array([mask_w, mask_h])[None, :]-1)
                    distances = np.zeros((len(points), n_gt), dtype=np.bool)
                    for p_x, (x, y) in enumerate(rounded_points):
                        distances[p_x] = stacked_masks[y, x]
                else:
                    # If the mask is in RLE form, its 100x more efficient to use mask_utils.iou
                    # against one-pixel masks for each point then to decode the masks into arrays
                    if one_pixel_masks is None:
                        mask_h, mask_w = masks[0]["size"]
                        rounded_points = np.round(points)
                        rounded_points = np.minimum(rounded_points, np.array([mask_w, mask_h])[None, :]-1)
                        one_pixel_masks = [point_to_rle(point, mask_h, mask_w) for point in rounded_points]
                    distances = mask_utils.iou(one_pixel_masks, masks, pyiscrowd=[0]*len(masks)) > 0

                valid_match = csr_matrix(distances)
                col_ind = maximum_bipartite_matching(valid_match)
                num_matches = (col_ind != -1).sum()
                pr = num_matches / len(points)
                rec = num_matches / n_gt
                matched = col_ind != -1
                assigned_gt = col_ind
            if pr > 0 and rec > 0:
                f1 = 2 * pr * rec / (pr + rec)
            else:
                f1 = 0
            max_pr = max(pr, max_pr)
            max_rec = max(rec, max_rec)
            max_f1 = max(f1, max_f1)
            if return_details and (best is None or f1 > best["f1"]):
                best = dict(f1=f1, annotator_ix=anno_ix, masks=masks, n_gt=len(masks),
                           matched=matched, assigned_gt=assigned_gt, distances=distances)
        if return_details:
            return max_pr, max_rec, max_f1, best
        return max_pr, max_rec, max_f1

    def __call__(self, points, annotations: List[List[np.ndarray]]):
        args = list(zip(points, annotations))
        if self.n_processes == 1:
            results = list(self._score_example_arg(arg) for arg in tqdm(args, disable=not self.pbar))
        else:
            with Pool(processes=self.n_processes) as pool:
                results = list(tqdm(pool.imap(
                    SegmentationPointingScorer._score_example_arg, args),
                    total=len(args), disable=not self.pbar))
        return np.array(results, dtype=np.float64)


class SACoGoldPointEvaluator(PredictionsEvaluator):
    pbar: bool = dataclasses.field(default=False, repr=False)
    n_processes: int = dataclasses.field(default=1, repr=False)

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        annotations = []
        points = []
        for metadata, model_points in zip(metadatas, predictions["points"]):
            gt = metadata["annotations"]
            w, h = metadata["image_size"]
            ex_masks = []
            for annotator in "abc":
                ex_masks.append([anno["segmentation"] for anno in gt[annotator]])

            # The mask annotations are (rarely) in a higher resolution than
            # the actual image, we resize the model's points to match the annotation
            if len(model_points):
                model_points = model_points[:, -2:]
            all_masks = flatten_lists(ex_masks)
            if any(all_masks) and len(model_points):
                if isinstance(all_masks[0], np.ndarray):
                    mask_h, mask_w = all_masks[0].shape
                else:
                    mask_h, mask_w = all_masks[0]["size"]
                if (mask_h, mask_w) != (h, w):
                    ratio = np.array([mask_w/w, mask_h/h])
                    model_points = model_points * ratio[None, :]
            points.append(model_points)
            annotations.append(ex_masks)

        scores = SegmentationPointingScorer(self.pbar, self.n_processes)(points, annotations)
        counts = np.array([max(len(masks) for masks in anno) for anno in annotations])
        weights = np.array([x.get("weight", 1.0) for x in metadatas])

        all_scores = {}
        for prefix, part in [
            ("all", scores),
            ("single", scores[counts == 1]),
            ("low_freq", scores[counts <= 3]),
            ("med_freq", scores[(counts <= 10) & (counts >= 3)]),
            ("high_freq", scores[counts >= 10])
        ]:
            all_scores[f"{prefix}_precision"] = part[:, 0]
            all_scores[f"{prefix}_recall"] = part[:, 1]
            all_scores[f"{prefix}_f1"] = part[:, 2]

        has_gt_mask = np.array([all(len(x) > 0 for x in anno) for anno in annotations])
        no_gt_mask = np.array([all(len(x) == 0 for x in anno) for anno in annotations])
        made_prediction = np.array([len(x) > 0 for x in points])
        all_scores["is_absent_acc"] = (~made_prediction)[no_gt_mask]
        all_scores["is_present_acc"] = made_prediction[has_gt_mask]

        all_scores = global_mean_dict(all_scores)

        to_sum = np.concatenate([ (scores*weights[:, None]).sum(0), [weights.sum()]])
        if get_world_size() > 1:
            to_sum = torch.as_tensor(to_sum, device=get_default_device())
            dist.all_reduce(to_sum)
            to_sum = to_sum.cpu().numpy()
        max_pr, max_rec, f1, w = to_sum
        all_scores["precision"] = max_pr / w
        all_scores["recall"] = max_rec / w
        all_scores["f1"] = f1 / w
        return all_scores


