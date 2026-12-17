import typing
from typing import Callable, Optional, List, Dict

import numpy as np

from olmo.config import BasePolymorphicConfig
from olmo.data.dynamic_packer import pack
from olmo.models.model import ModelBase


class BaseModelConfig(BasePolymorphicConfig):
    """Base class for Model configs"""
    subclass_type: typing.ClassVar[str] = "model"

    def build_preprocessor(
        self,
        for_inference,
        is_training=True,
        max_text_len: Optional[int] = None,
        max_seq_len: Optional[int] = None,
    ) -> Callable[[Dict, np.random.RandomState], Dict]:
        """
        Build a preprocessor that processes individual examples

        :param for_inference: If the examples will be used for inference
        :param is_training: If train-time augmentation should be applied
        :param max_text_len: Max number of text tokens
        :param max_seq_len: Sequence length examples will get truncated to
        """
        raise NotImplementedError()

    def build_collator(
        self,
        shapes_to_pad_to,
        pad_mode: str,
        include_metadata=True
    ) -> Callable[List[Dict], Dict]:
        """
        Build a collator to build batches from preprocessed examples,

        :param shapes_to_pad_to:
        :param pad_mode: How to truncate/pad data
        :param include_metadata: If the collator should pass through metadata
                                 (usually only used or evaluation)
        """
        raise NotImplementedError()

    def build_packer(self) -> Callable[List[Dict], Dict]:
        """
        Builds a function that packs multiple examples into a single sequence
        """
        return pack

    def build_model(self, device=None) -> ModelBase:
        """
        Build a model that takes batches from the collator as input
        """
        raise NotImplementedError()

    def post_process(self, batch, generation_outputs, metadata: List) -> Dict[str, List]:
        """
        Post-process the output from `generate`. Common fields evaluators expect include:

        predictions_text: The un-tokenized output text
        points: A list of [[instance_id, image_id/timestamp, x, y]] output points
        """
        raise NotImplementedError()


class PointsWithTextModel(BaseModelConfig, in_union=False):
    """Does standard Molmo/Molmo2 text post-processing"""
    data_formatter: typing.Any = None

    def build_tokenizer(self):
        raise NotImplementedError()

    def post_process(self, batch, generation_outputs, metadata: List) -> Dict[str, typing.Any]:
        tok = self.build_tokenizer()
        input_tokens = generation_outputs.token_ids[:, 0].detach().cpu().numpy()
        prompt_tokens = batch["input_ids"].detach().cpu().numpy()
        prediction_text = [tok.decode(x[x >= 0]) for x in input_tokens]
        formatter = self.data_formatter.point_formatter

        def _extract_points(txt, meta):
            # text-only eval tasks (e.g. multi-view pointing, which scores off
            # predictions_text) use a formatter without point extraction; [] is fine
            try:
                return formatter.extract_points(txt, meta)
            except NotImplementedError:
                return []
        return {
            "predictions": input_tokens,
            "prompts": prompt_tokens,
            "points": [_extract_points(txt, meta) for meta, txt in
                       zip(metadata, prediction_text)],
            "predictions_text": prediction_text,
            "prompts_text": [tok.decode(x[x >= 0]) for x in prompt_tokens],
        }

