"""CPU decoder integration for the opt-in frame timestamp protocol."""

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from olmo.data.video_loader import TimeSampler, load_video_torchcodec


@pytest.fixture
def video_path(tmp_path: Path) -> Path:
    path = tmp_path / "two-fps.mp4"
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=2)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for index in range(250):
            pixels = np.full((32, 32, 3), index % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.mark.parametrize(
    "max_frames,mode", [(128, "uniform"), (384, "uniform_last_frame")]
)
@pytest.mark.parametrize("clip", [None, (2.5, 124.0)])
def test_frame_timestamps_match_real_decoder_and_preserve_pixels(
    video_path: Path, max_frames: int, mode: str, clip: tuple[float, float] | None
) -> None:
    decoders = pytest.importorskip("torchcodec.decoders")
    sampler = TimeSampler(max_frames=max_frames, frame_sample_mode=mode, max_fps=(2,))
    legacy_frames, requested, *_ = load_video_torchcodec(
        str(video_path), sampler, clip=clip
    )
    frames, actual, *_ = load_video_torchcodec(
        str(video_path), sampler, clip=clip, use_frame_timestamps=True
    )
    decoder = decoders.VideoDecoder(
        str(video_path), seek_mode="exact", num_ffmpeg_threads=1
    )
    offset = decoder.metadata.begin_stream_seconds_from_content + (
        clip[0] if clip else 0
    )
    seconds = np.clip(
        requested + offset,
        decoder.metadata.begin_stream_seconds_from_content + 1e-6,
        decoder.metadata.end_stream_seconds_from_content - 1e-6,
    )
    expected = decoder.get_frames_played_at(seconds.tolist())

    np.testing.assert_array_equal(frames, legacy_frames)
    np.testing.assert_array_equal(actual, expected.pts_seconds.numpy() - offset)
    np.testing.assert_array_equal(actual * 2, np.floor(actual * 2))
    if max_frames == 128 or clip is None:
        assert np.any(actual != requested)
    else:
        np.testing.assert_array_equal(actual, requested)


def test_variable_frame_timestamps_match_lossless_video_pixels(tmp_path: Path) -> None:
    pytest.importorskip("torchcodec.decoders")
    path = tmp_path / "variable-fps.mkv"
    milliseconds = np.array([0, 33, 110, 250, 600, 700, 950, 1250])
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("ffv1", rate=1000)
        stream.width = stream.height = 32
        stream.pix_fmt = "bgr0"
        for index, timestamp in enumerate(milliseconds):
            pixels = np.full((32, 32, 3), index * 20, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = int(timestamp)
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    sampler = TimeSampler(max_frames=6, frame_sample_mode="uniform", max_fps=(10,))
    legacy_frames, requested, *_ = load_video_torchcodec(str(path), sampler)
    frames, actual, *_ = load_video_torchcodec(
        str(path), sampler, use_frame_timestamps=True
    )
    frame_indices = frames[:, 0, 0, 0] // 20
    np.testing.assert_array_equal(frames, legacy_frames)
    np.testing.assert_allclose(
        actual, milliseconds[frame_indices] / 1000, rtol=0, atol=5e-10
    )
    assert np.any(actual != requested)
