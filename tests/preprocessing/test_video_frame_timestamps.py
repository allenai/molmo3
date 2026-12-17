"""Regression checks for decoded timestamps used by video grounding."""

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from olmo.data.video_loader import (
    FrameSampler,
    TimeSampler,
    VideoLoaderConfig,
    _relative_frame_timestamps,
    load_video_torchcodec,
)


@pytest.fixture
def decoder(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(
        begin=0.0, duration=124.5, fail_last=False, fail_message=None, frame_times=None
    )

    class Decoder:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.metadata = SimpleNamespace(
                average_fps=2.0,
                begin_stream_seconds_from_content=state.begin,
                end_stream_seconds_from_content=state.begin + state.duration,
                duration_seconds=state.duration,
                num_frames=(
                    int(state.duration * 2)
                    if state.frame_times is None
                    else len(state.frame_times)
                ),
            )

        def get_frames_at(self, indices: np.ndarray | list[int]) -> SimpleNamespace:
            indices = np.asarray(indices)
            pixels = np.broadcast_to(
                indices[:, None, None, None], (len(indices), 3, 2, 2)
            ).copy()
            pts = state.begin + (
                indices / 2 if state.frame_times is None else state.frame_times[indices]
            )
            return SimpleNamespace(
                data=SimpleNamespace(numpy=lambda: pixels),
                pts_seconds=SimpleNamespace(numpy=lambda: pts),
            )

        def get_frames_played_at(self, timestamps: list[float]) -> SimpleNamespace:
            if state.fail_message:
                raise RuntimeError(state.fail_message)
            if (
                state.fail_last
                and timestamps
                and timestamps[-1] >= state.begin + state.duration - 1e-5
            ):
                raise RuntimeError("no more frames left to decode")
            relative = np.asarray(timestamps) - state.begin
            indices = (
                np.floor(relative * 2).astype(int)
                if state.frame_times is None
                else np.searchsorted(state.frame_times, relative, side="right") - 1
            )
            return self.get_frames_at(indices)

        def get_frame_at(self, index: int) -> SimpleNamespace:
            batch = self.get_frames_at([index])
            return SimpleNamespace(
                data=SimpleNamespace(numpy=lambda: batch.data.numpy()[0]),
                pts_seconds=float(batch.pts_seconds.numpy()[0]),
            )

        def __getitem__(self, index: int) -> SimpleNamespace:
            return self.get_frame_at(self.metadata.num_frames + index).data

    package = ModuleType("torchcodec")
    module = ModuleType("torchcodec.decoders")
    module.VideoDecoder = Decoder
    package.decoders = module
    monkeypatch.setitem(sys.modules, "torchcodec", package)
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", module)
    return state


def test_decoded_timestamps_fix_off_grid_points_without_changing_pixels(
    decoder: SimpleNamespace,
) -> None:
    sampler = TimeSampler(max_frames=128, frame_sample_mode="uniform", max_fps=(2,))
    legacy_frames, requested, *_ = load_video_torchcodec("video.mp4", sampler)
    frames, actual, *_ = load_video_torchcodec(
        "video.mp4", sampler, use_frame_timestamps=True
    )

    assert requested[53] == 51.55078125
    assert actual[53] == 51.5
    np.testing.assert_array_equal(frames, legacy_frames)
    np.testing.assert_array_equal(actual, np.floor(requested * 2) / 2)
    assert all(t * 2 == int(t * 2) for t in actual)


@pytest.mark.parametrize("begin", [0.0, 0.1, 10.0])
@pytest.mark.parametrize("clip", [None, (2.5, 4.5)])
def test_timestamps_are_relative_to_stream_and_clip(
    decoder: SimpleNamespace, begin: float, clip: tuple[float, float] | None
) -> None:
    decoder.begin = begin
    decoder.duration = 5.0
    sampler = TimeSampler(
        max_frames=3, frame_sample_mode="uniform_last_frame", max_fps=(2,)
    )
    frames, timestamps, *_ = load_video_torchcodec(
        "video.mp4", sampler, clip=clip, use_frame_timestamps=True
    )
    offset = clip[0] if clip else 0.0
    np.testing.assert_array_equal(timestamps, frames[:, 0, 0, 0] / 2 - offset)
    assert timestamps[0] == 0.0
    assert timestamps[-1] <= (clip[1] - clip[0] if clip else decoder.duration)
    if clip is None:
        assert timestamps[-1] == 4.5


@pytest.mark.parametrize("duration", [0.5, 4.0])
def test_last_frame_fallback_preserves_the_replacement_frame_timestamp(
    decoder: SimpleNamespace, duration: float
) -> None:
    decoder.duration = duration
    decoder.begin = 10.0
    decoder.fail_last = True
    sampler = TimeSampler(
        max_frames=4, frame_sample_mode="uniform_last_frame", max_fps=(2,)
    )
    frames, timestamps, *_ = load_video_torchcodec(
        "video.mp4", sampler, use_frame_timestamps=True
    )
    np.testing.assert_array_equal(timestamps, frames[:, 0, 0, 0] / 2)
    assert timestamps[-1] == max(0, int(duration * 2) - 2) / 2


def test_frame_sampler_uses_decoded_timestamps_relative_to_clip(
    decoder: SimpleNamespace,
) -> None:
    decoder.begin = 10.0
    decoder.duration = 5.0
    sampler = FrameSampler(max_frames=3, frame_sample_mode="uniform")
    frames, timestamps, *_ = load_video_torchcodec(
        "video.mp4", sampler, clip=(1.5, 4.0), use_frame_timestamps=True
    )
    np.testing.assert_array_equal(timestamps, frames[:, 0, 0, 0] / 2 - 1.5)


def test_fractional_stream_start_does_not_break_exact_timestamp_keys(
    decoder: SimpleNamespace,
) -> None:
    decoder.begin = 0.1
    decoder.duration = 6.0
    sampler = FrameSampler(max_frames=3, frame_sample_mode="uniform")
    frames, timestamps, *_ = load_video_torchcodec(
        "video.mp4", sampler, use_frame_timestamps=True
    )
    np.testing.assert_array_equal(timestamps, frames[:, 0, 0, 0] / 2)
    assert timestamps[-1] == 4.0


@pytest.mark.parametrize(
    "sampler",
    [
        TimeSampler(max_frames=4, frame_sample_mode="uniform", max_fps=(10,)),
        FrameSampler(max_frames=4, frame_sample_mode="uniform"),
    ],
)
def test_variable_frame_times_match_decoded_pixels(
    decoder: SimpleNamespace, sampler: TimeSampler | FrameSampler
) -> None:
    decoder.begin = 0.1
    decoder.duration = 1.2
    decoder.frame_times = np.array([0.0, 1001 / 30000, 0.11, 0.34, 0.65, 1.19])
    legacy_frames, requested, *_ = load_video_torchcodec("video.mp4", sampler)
    frames, actual, *_ = load_video_torchcodec(
        "video.mp4", sampler, use_frame_timestamps=True
    )
    expected = decoder.frame_times[frames[:, 0, 0, 0]]
    np.testing.assert_array_equal(frames, legacy_frames)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-10)
    assert np.any(actual != requested)


def test_decoder_failures_other_than_last_frame_are_not_swallowed(
    decoder: SimpleNamespace,
) -> None:
    decoder.fail_message = "invalid codec data"
    with pytest.raises(RuntimeError, match="invalid codec data"):
        load_video_torchcodec(
            "video.mp4",
            TimeSampler(frame_sample_mode="uniform"),
            use_frame_timestamps=True,
        )


@pytest.mark.parametrize("method", ["torchcodec_exact", "torchcodec_approx"])
def test_frame_timestamp_config_is_opt_in(method: str) -> None:
    assert VideoLoaderConfig().build_video_loader().use_frame_timestamps is False
    loader = VideoLoaderConfig(
        loading_method=method, use_frame_timestamps=True
    ).build_video_loader()
    assert loader.use_frame_timestamps is True


@pytest.mark.parametrize(
    "method", ["av", "decord_with_av_fallback", "torchcodec_exact_dummy"]
)
def test_unsupported_decoders_reject_frame_timestamp_mode(method: str) -> None:
    with pytest.raises(ValueError, match="use_frame_timestamps"):
        VideoLoaderConfig(
            loading_method=method, use_frame_timestamps=True
        ).build_video_loader()


def test_timestamp_precision_keeps_ntsc_and_irregular_frame_times() -> None:
    expected = np.array([0.0, 1001 / 30000, 0.12731, 0.239847, 4.0])
    actual = _relative_frame_timestamps(expected + 0.1, 0.1)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-10)
    assert actual[-1] == 4.0
    assert 0 < actual[1] < 0.5
