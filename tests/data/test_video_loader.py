import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from olmo.data.video_loader import VideoFrames, VideoLoaderConfig
from olmo.models.model_config import BaseModelConfig
from olmo.models.molmo.molmo import MolmoConfig
from olmo.models.molmo2.molmo2 import Molmo2Config
from olmo.models.molmo3.molmo3 import Molmo3Config
from olmo.preprocessing.image_preprocessor import ImagePreprocessor
from olmo.preprocessing.video_preprocessor import VideoPreprocessorConfig


@pytest.mark.parametrize("model_class", [Molmo2Config, Molmo3Config])
@pytest.mark.parametrize("loader_class", [BaseModelConfig, MolmoConfig])
@pytest.mark.parametrize("threads", [None, 0, 4])
def test_checkpoint_video_threads(model_class, loader_class, threads):
    raw = OmegaConf.to_container(OmegaConf.structured(model_class()))
    video = raw["mm_preprocessor"]["video"]
    if threads is None:
        video.pop("num_ffmpeg_threads", None)
    else:
        video["num_ffmpeg_threads"] = threads
    cfg = loader_class.load(OmegaConf.create({"model": raw}), key="model")
    expected = 1 if threads is None else threads
    assert cfg.mm_preprocessor.video.num_ffmpeg_threads == expected
    assert cfg.mm_preprocessor.video.build_video_loader().num_ffmpeg_threads == expected


@pytest.mark.parametrize("model_class", [Molmo2Config, Molmo3Config])
@pytest.mark.parametrize("loader_class", [BaseModelConfig, MolmoConfig])
@pytest.mark.parametrize("timestamps", [None, True, False])
def test_checkpoint_frame_timestamps(model_class, loader_class, timestamps):
    raw = OmegaConf.to_container(OmegaConf.structured(model_class()))
    video = raw["mm_preprocessor"]["video"]
    if timestamps is None:
        video.pop("use_frame_timestamps", None)
    else:
        video["use_frame_timestamps"] = timestamps
    cfg = loader_class.load(OmegaConf.create({"model": raw}), key="model")
    assert cfg.mm_preprocessor.video.use_frame_timestamps == (timestamps is True)


@pytest.mark.parametrize("time_mode,prefixes", [
    ("none", ["", ""]),
    ("per-frame-compact", ["0.5 ", " 1.5 "]),
    ("per-frame", ["time 0.50 ", " time 1.50 "]),
    ("numbered-frames", ["1: ", " 2: "]),
])
@pytest.mark.parametrize("timestamps", [None, True, False])
@pytest.mark.parametrize("per_frame_tokens", [False, True])
def test_frame_timestamp_tokens(time_mode, prefixes, timestamps, per_frame_tokens):
    tokenizer = SimpleNamespace(
        encode=lambda text: list(map(ord, text)), frame_start_token_id=-1,
        frame_end_token_id=-2, image_patch_token_id=-3,
    )
    image_preprocessor = ImagePreprocessor(
        image_patch_size=2, base_image_input_size=(6, 6), normalize_on_gpu=True)
    options = {} if timestamps is None else {"use_frame_timestamps": timestamps}
    config = VideoPreprocessorConfig(
        time_mode=time_mode, per_frame_special_token=per_frame_tokens,
        loading_method="torchcodec_exact", **options)
    preprocessor = config.build_video_preprocessor(tokenizer, image_preprocessor)
    frames = VideoFrames(
        np.arange(216, dtype=np.uint8).reshape(2, 6, 6, 3), np.array([0.5, 1.5]), None)
    output = preprocessor(frames, rng=np.random.RandomState(50189))
    expected = [] if per_frame_tokens else [-1]
    for prefix in prefixes:
        expected += list(map(ord, prefix))
        expected += [-1, -3, -2] if per_frame_tokens else [-3]
    expected += [] if per_frame_tokens else [-2]
    np.testing.assert_array_equal(output.tokens, expected)
    np.testing.assert_array_equal(frames.timestamps, [0.5, 1.5])
    expected_images = frames.frames.reshape(2, 3, 2, 3, 2, 3).transpose(0, 1, 3, 2, 4, 5).reshape(2, 9, 12)
    np.testing.assert_array_equal(output.images, expected_images)


@pytest.mark.parametrize("method,seek_mode", [
    ("torchcodec_exact", "exact"),
    ("torchcodec_approx", "approximate"),
    ("torchcodec_exact_dummy", "exact"),
])
@pytest.mark.parametrize("threads", [None, 0, 4])
def test_torchcodec_video_threads(monkeypatch, method, seek_mode, threads):
    decoder = Mock()
    decoder.metadata = SimpleNamespace(
        average_fps=2, duration_seconds=2,
        begin_stream_seconds_from_content=0, end_stream_seconds_from_content=2,
    )
    decoder.get_frames_played_at.return_value = SimpleNamespace(
        data=torch.zeros((2, 3, 2, 2), dtype=torch.uint8))
    decoders = ModuleType("torchcodec.decoders")
    decoders.VideoDecoder = Mock(return_value=decoder)
    monkeypatch.setitem(sys.modules, "torchcodec", ModuleType("torchcodec"))
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", decoders)

    options = {} if threads is None else {"num_ffmpeg_threads": threads}
    loader = VideoLoaderConfig(
        loading_method=method, cache_videos=False, time_sampling=True,
        frame_sample_mode="uniform", max_frames=2, **options,
    ).build_video_loader()
    frames = loader("fixture.mp4")
    assert len(frames) == 2
    decoders.VideoDecoder.assert_called_once_with(
        "fixture.mp4", seek_mode=seek_mode,
        num_ffmpeg_threads=1 if threads is None else threads,
    )
