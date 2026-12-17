"""Evaluators for the spatial benchmarks in olmo/data/spatial_benchmarks.py

Ported from the molmo3/dynamic-resolution era evaluators; metrics follow the EASI
implementations (3DSRBench, SITE-Bench, ViewSpatial-Bench, MindCube-Bench) and the
official SPAR-Bench / OmniSpatial protocols.
"""
import logging
import re
from collections import defaultdict, Counter
from functools import lru_cache
from typing import ClassVar, Optional

import numpy as np

from olmo.eval.predictions_evaluator import (
    PredictionsEvaluator, gather_examples_as_html, get_openai_key,
    global_mean,
)
from olmo.eval.vqa import extract_answer_letter, mc_max_letter
from olmo.torch_util import get_global_rank

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _openai_client():
    from openai import OpenAI
    return OpenAI(api_key=get_openai_key())


class SpatialBenchEvaluatorBase(PredictionsEvaluator):
    """Shared answer extraction / scoring for the spatial MC benchmarks"""

    REJECT_PHRASES: ClassVar = [
        "Sorry, I can't help with images of people yet.",
        "I can't process this file.",
        "I'm sorry, but without the image provided",
        'Cannot determine the answer'
    ]

    n_to_log: Optional[int] = None
    use_llm_judge: bool = False
    test_mode: bool = False

    def _build_choices_dict(self, options):
        return {chr(ord('A') + i): opt for i, opt in enumerate(options)}

    def _can_infer_option(self, answer, choices):
        """EASI's can_infer_option: look for option letters in answer text"""
        answer = str(answer)
        if any(err in answer for err in self.REJECT_PHRASES):
            return 'Z'

        answer_mod = answer
        for c in '.()[],:;!*#{}':
            answer_mod = answer_mod.replace(c, ' ')
        splits = [x.strip() for x in answer_mod.split()]

        choice_keys = list(choices.keys())
        count = sum(1 for c in choice_keys if c in splits)

        if count == 1:
            for ch in choice_keys:
                if ch in splits and splits.index(ch) > (len(splits) - 5):
                    return ch
        elif count == 0:
            z_count = sum(1 for x in ['Z', ''] if x in splits)
            if z_count == 1:
                return 'Z'
        return False

    def _can_infer_text(self, answer, choices):
        """EASI's can_infer_text: check if option text is contained in answer"""
        answer_lower = answer.lower()
        if len(answer_lower) > 2 * sum(len(str(v)) for v in choices.values()):
            return False

        cands = [k for k, v in choices.items() if str(v).lower() in answer_lower]
        return cands[0] if len(cands) == 1 else False

    def _can_infer(self, answer, choices):
        return self._can_infer_option(answer, choices) or self._can_infer_text(answer, choices)

    def _get_chat_response(self, prompt, max_tokens=10, retries=3):
        for attempt in range(retries):
            try:
                response = _openai_client().chat.completions.create(
                    model="gpt-4o-2024-08-06",
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=max_tokens,
                    temperature=0.0
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                if attempt == retries - 1:
                    return ""
                log.warning(f"LLM judge request failed (attempt {attempt + 1}/{retries}): {e}")
        return ""

    def _extract_answer(self, pred, options, question=None, use_fallback=True):
        """Extract answer option: heuristic first, then LLM judge if enabled"""
        if not options:
            return None

        choices = self._build_choices_dict(options)

        ret = extract_answer_letter(pred, mc_max_letter(options)) or self._can_infer(pred, choices)
        if ret:
            return ret

        if self.use_llm_judge and question:
            option_str = "\n".join(f"{chr(ord('A') + i)}. {opt}" for i, opt in enumerate(options))
            prompt = (
                'You are an AI assistant who will help me to match '
                'an answer with several options of a single-choice question. '
                'You are provided with a question, several options, and an answer, '
                'and you need to find which option is most similar to the answer. '
                'If the meaning of all options are significantly different from the answer, output Z. '
                'Your should output a single uppercase character in A, B, C, D, E, F (if they are valid options), and Z. \n'
                'Example 1: \n'
                'Question: What is the main object in image?\nOptions: A. teddy bear B. rabbit C. cat D. dog\n'
                'Answer: a cute teddy bear\nYour output: A\n'
                'Example 2: \n'
                'Question: What is the main object in image?\nOptions: A. teddy bear B. rabbit C. cat D. dog\n'
                'Answer: Spider\nYour output: Z\n'
                '\n\n'
                f'Question: {question}?\nOptions: {option_str}\nAnswer: {pred}\nYour output: '
            )

            for _ in range(3):
                llm_response = self._get_chat_response(prompt)
                if llm_response and 'Failed to obtain answer via API' not in llm_response:
                    ret = self._can_infer(llm_response, choices)
                    if ret:
                        return ret

        if use_fallback:
            pred_clean = pred.strip().upper()
            if len(pred_clean) == 1 and pred_clean in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                if pred_clean in choices:
                    return pred_clean

        return None

    def _extract_ground_truth_answer(self, metadata):
        """Extract ground truth answer letter from metadata, trying multiple sources"""
        answer = metadata.get("answer", "")
        if answer and len(answer) == 1 and answer in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            return answer

        answer_idx = metadata.get("answer_idx")
        if answer_idx is not None and isinstance(answer_idx, (int, np.integer)):
            return chr(ord("A") + int(answer_idx))

        answers = metadata.get("answers", [])
        if answers and len(answers) > 0:
            answer_str = str(answers[0]).strip().upper()
            if len(answer_str) == 1 and answer_str in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                return answer_str

        return None

    def _normalize_prediction(self, pred, extract_answer_tags=False):
        pred = pred.strip()

        if extract_answer_tags and "<answer>" in pred and "</answer>" in pred:
            match = re.search(r'<answer>(.*?)</answer>', pred, re.IGNORECASE | re.DOTALL)
            if match:
                pred = match.group(1).strip()
        elif "Answer:" in pred:
            pred = pred.split("Answer:")[1].strip()
        elif "\n" in pred:
            preds = [" ".join(x.strip().split()) for x in pred.split("\n")]
            pred = Counter(preds).most_common(1)[0][0]
        else:
            pred = " ".join(pred.strip().split())

        return pred

    def _extract_question(self, full_question, separators=None, special_handling=None):
        """Extract question text by removing the options part"""
        if not full_question:
            return ""

        if special_handling:
            return special_handling(full_question)

        if separators is None:
            separators = ["Options:", "Please select", "Give me the answer"]

        question = ""
        for sep in separators:
            if sep in full_question:
                question = full_question.split(sep)[0].strip()
                break

        if not question:
            question = full_question.strip()

        return question

    def _compute_hit(self, pred_option_letter, answer_idx):
        pred_idx = ord(pred_option_letter) - ord("A") if pred_option_letter and pred_option_letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" else None
        return 1 if (pred_idx is not None and answer_idx is not None and pred_idx == answer_idx) else 0

    def _handle_test_mode(self, metadata, pred, ex_ix, dataset_name=None):
        """Test mode: replace prediction with the ground truth answer"""
        answer = self._extract_ground_truth_answer(metadata)

        if answer:
            return answer, answer
        else:
            if ex_ix < 5:
                log.warning(f"Test mode: Could not extract valid ground truth answer (answer_idx={metadata.get('answer_idx')}), using original prediction")
            return pred, None

    def _compute_category_metrics(self, score_lists, task_categories):
        """Overall + per-category accuracy; per-device dict for logging, global dict for results"""
        per_device_out = {}
        out = {}

        per_device_out["overall_accuracy"] = float(np.mean(score_lists["all"]) if len(score_lists["all"]) > 0 else 0.0)
        out["overall_accuracy"] = global_mean(score_lists["all"])

        for cat in task_categories:
            cat_key = f"category_{cat}"
            out[f"{cat}_accuracy"] = global_mean(score_lists.get(cat_key, []))
            if cat_key in score_lists and len(score_lists[cat_key]) > 0:
                per_device_out[f"{cat}_accuracy"] = float(np.mean(score_lists[cat_key]))

        return per_device_out, out

    def _log_metrics(self, overall_acc, category_accs, task_categories, dataset_name, test_mode, metric="accuracy"):
        if get_global_rank() != 0:
            return

        log.info("=" * 80)
        log.info(f"{dataset_name} Evaluation Results:")
        log.info("=" * 80)
        log.info(f"Overall {metric}: {overall_acc:.4f} ({overall_acc*100:.2f}%)")
        log.info("-" * 80)
        log.info(f"Per-Category {metric}:")
        for cat in task_categories:
            cat_key = f"{cat}_{metric}"
            if cat_key in category_accs:
                ret = float(category_accs[cat_key])
                log.info(f"  {cat}: {ret:.4f} ({ret*100:.2f}%)")
        log.info("=" * 80)

        if test_mode:
            if abs(overall_acc - 1.0) < 0.001:
                log.info(f"TEST MODE PASSED: Got 100% {metric} as expected")
            else:
                log.error(f"TEST MODE FAILED: Expected 100% {metric}, got {overall_acc*100:.2f}%")


class MindCubeBenchEval(SpatialBenchEvaluatorBase):
    """MindCube-Bench (arXiv:2506.21458), EASI protocol"""

    TASK_CATEGORIES: ClassVar = ['rotation', 'among', 'around']

    @property
    def use_official_answer_extraction(self):
        return not self.use_llm_judge

    # Taken from the official mindcube codebase
    def _extract_answer_official(self, pred):
        """Extract the last matching answer letter (A-E) by pattern priority"""
        if not pred:
            return None

        letter = extract_answer_letter(pred, "E")
        if letter:
            return letter

        simple_pattern_matches = list(re.finditer(r"([A-E])\.", pred))
        if simple_pattern_matches:
            return simple_pattern_matches[-1].group(1)

        answer_section_match = re.search(r"<Answer>(.*?)(?:<|$)", pred, re.DOTALL)
        if answer_section_match:
            answer_section = answer_section_match.group(1)
            for pattern in [r"[Mm]y answer is ([A-E])", r"[Mm]y answer is ([A-E])\.", r"[Tt]he answer is ([A-E])", r"(?:Answer: )?([A-E])\.", r"\b([A-E])\b"]:
                matches = list(re.finditer(pattern, answer_section))
                if matches:
                    return matches[-1].group(1)

        patterns = [
            r'(?:Answer: )?([A-E])\. [A-Za-z0-9 \-\(\)\'",]+(?=(?:\n|$|\.|"))',
            r'(?:Answer: )?([A-E])\. [A-Za-z0-9 \-\(\)\'"]+',
            r"(?:^|\n)(?:Answer: )?([A-E])(?:\.|$|\s)",
            r"[\*\"]([A-E])[\*\"]",
            r"\bAnswer:?\s*([A-E])\b",
            r"[Mm]y answer is ([A-E])",
            r"[Mm]y answer is ([A-E])\.",
            r"answer is ([A-E])",
        ]

        for pattern in patterns:
            matches = list(re.finditer(pattern, pred))
            if matches:
                return matches[-1].group(1)

        lines = pred.split("\n")
        line_matches = []
        for i, line in enumerate(lines):
            match = re.search(r'([A-E])\. [A-Za-z0-9 \-\(\)\'",]+', line)
            if match:
                line_matches.append((i, match.group(1)))
        if line_matches:
            return line_matches[-1][1]

        for i in reversed(range(len(lines))):
            match = re.search(r"\b([A-E])\b", lines[i])
            if match:
                return match.group(1)

        return None

    def __call__(self, metadatas, predictions, tokenizer, output_dir=None):
        response_text = predictions["predictions_text"]
        vocab = tokenizer
        score_lists = defaultdict(list)

        if self.test_mode:
            log.info("MindCubeBench TEST MODE: Using ground truth answers as predictions")

        for ex_ix, pred in enumerate(response_text):
            metadata = metadatas[ex_ix]

            options = metadata.get("options", [])
            answer_idx = metadata.get("answer_idx")

            if self.test_mode:
                pred, _ = self._handle_test_mode(metadata, pred, ex_ix, "MindCubeBench")

            if self.use_official_answer_extraction:
                pred_option_letter = self._extract_answer_official(pred)
            else:
                def mindcube_question_handler(full_question):
                    if not full_question:
                        return ""
                    question_clean = full_question.replace("<image>", "").strip()
                    if "[Question]" in question_clean:
                        return question_clean.split("[Question]")[-1].strip()
                    elif "Question:" in question_clean:
                        return question_clean.split("Question:")[-1].strip()
                    else:
                        return question_clean.strip()

                question = self._extract_question(metadata.get("question", ""), special_handling=mindcube_question_handler)
                pred = self._normalize_prediction(pred, extract_answer_tags=True)
                pred_option_letter = self._extract_answer(pred, options, question, use_fallback=True)

            hit = self._compute_hit(pred_option_letter, answer_idx)

            score_lists["all"].append(hit)
            category = metadata.get("category")
            if category:
                score_lists[f"category_{category}"].append(hit)

        per_device_out, out = self._compute_category_metrics(score_lists, self.TASK_CATEGORIES)
        self._log_metrics(per_device_out["overall_accuracy"], per_device_out, self.TASK_CATEGORIES, "MindCubeBench", self.test_mode)

        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, score_lists["all"],
            )

        return out


