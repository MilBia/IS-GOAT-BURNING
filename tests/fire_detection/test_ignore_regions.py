"""Tests for configurable local CV ignore regions (#148)."""

from __future__ import annotations

from unittest.mock import MagicMock
from unittest.mock import patch

import cv2
import numpy as np
from pydantic import ValidationError
import pytest

from is_goat_burning.config import Settings
from is_goat_burning.fire_detection.detectors import MAX_PIXEL_VALUE
from is_goat_burning.fire_detection.detectors import CPUFireDetector
from is_goat_burning.fire_detection.detectors import CUDAFireDetector
from is_goat_burning.fire_detection.detectors import OpenCLFireDetector
from is_goat_burning.fire_detection.detectors import _build_keep_mask
from is_goat_burning.fire_detection.detectors import _create_local_detector
from is_goat_burning.fire_detection.detectors import create_fire_detector

HEIGHT, WIDTH = 240, 320
AREA = HEIGHT * WIDTH
LOWER = np.array([18, 50, 50], dtype="uint8")
UPPER = np.array([35, 255, 255], dtype="uint8")
FLAME_BGR = (0, 200, 255)


def _frame_with_blocks(*blocks: tuple[int, int, int, int], size: tuple[int, int] = (HEIGHT, WIDTH)) -> np.ndarray:
    """Builds a dark frame with warm fire-colored rectangles ``(x1, y1, x2, y2)``."""
    h, w = size
    frame = np.full((h, w, 3), 20, dtype=np.uint8)
    for x1, y1, x2, y2 in blocks:
        frame[y1:y2, x1:x2] = FLAME_BGR
    return frame


def test_settings_ignore_regions_defaults_and_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies default empty list and JSON parsing of normalized ignore regions."""
    monkeypatch.delenv("FIRE_DETECTION_IGNORE_REGIONS", raising=False)
    default_settings = Settings(SOURCE="mock://source", _env_file=None)
    assert default_settings.fire_detection_ignore_regions == []

    monkeypatch.setenv("FIRE_DETECTION_IGNORE_REGIONS", "[[0.0, 0.5, 0.4, 1.0], [0.7, 0.4, 1.0, 1.0]]")
    parsed = Settings(SOURCE="mock://source", _env_file=None)
    assert parsed.fire_detection_ignore_regions == [(0.0, 0.5, 0.4, 1.0), (0.7, 0.4, 1.0, 1.0)]


@pytest.mark.parametrize(
    "raw_value",
    [
        "[[-0.1, 0.0, 0.5, 0.5]]",
        "[[0.0, 0.0, 1.1, 0.5]]",
        "[[0.5, 0.0, 0.5, 0.5]]",
        "[[0.6, 0.0, 0.4, 0.5]]",
        "[[0.0, 0.5, 0.4, 0.5]]",
        "[[0.0, 0.7, 0.4, 0.3]]",
        "[[0.0, 0.0, 1.0, 1.0]]",
        "[[0.0, 0.0, 0.5]]",
    ],
)
def test_settings_rejects_invalid_ignore_regions(monkeypatch: pytest.MonkeyPatch, raw_value: str) -> None:
    """Verifies out-of-range, inverted, malformed, and full-frame regions fail validation."""
    monkeypatch.setenv("FIRE_DETECTION_IGNORE_REGIONS", raw_value)
    with pytest.raises(ValidationError):
        Settings(SOURCE="mock://source", _env_file=None)


def test_settings_rejects_non_finite_ignore_regions() -> None:
    """Verifies NaN and Inf coordinates are rejected."""
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            Settings(SOURCE="mock://source", fire_detection_ignore_regions=[(0.0, 0.0, bad, 0.5)], _env_file=None)


def test_build_keep_mask_zeroes_expected_pixels() -> None:
    """Verifies normalized rectangles map to zeroed pixel blocks and keep the rest at 255."""
    mask = _build_keep_mask(100, 200, [(0.0, 0.5, 0.25, 1.0), (0.75, 0.0, 1.0, 0.5)])
    assert mask.dtype == np.uint8
    assert mask.shape == (100, 200)
    assert (mask[50:100, 0:50] == 0).all()
    assert (mask[0:50, 150:200] == 0).all()
    assert (mask[0:50, 0:150] == MAX_PIXEL_VALUE).all()
    assert (mask[50:100, 50:200] == MAX_PIXEL_VALUE).all()


@pytest.mark.asyncio
@pytest.mark.parametrize("relative_threshold", [None, 0.23])
async def test_cpu_detector_ignores_moving_fire_inside_ignored_region(relative_threshold: float | None) -> None:
    """Moving flame entirely inside an ignored rectangle must not trigger detection."""
    regions = [(0.5, 0.0, 1.0, 1.0)]
    detector = CPUFireDetector(
        margin=int(0.01 * AREA),
        lower=LOWER,
        upper=UPPER,
        relative_threshold=relative_threshold,
        ignore_regions=regions,
    )
    f1 = _frame_with_blocks((180, 60, 220, 100))
    f2 = _frame_with_blocks((230, 60, 270, 100))

    assert (await detector.detect(f1))[0] is False
    fire, annotated = await detector.detect(f2)
    assert fire is False
    assert (annotated[:, 160:] == 0).all()


@pytest.mark.asyncio
@pytest.mark.parametrize("relative_threshold", [None, 0.23])
async def test_cpu_detector_detects_moving_fire_outside_ignored_region(relative_threshold: float | None) -> None:
    """Moving flame outside ignored rectangles triggers detection normally."""
    regions = [(0.5, 0.0, 1.0, 1.0)]
    detector = CPUFireDetector(
        margin=int(0.005 * AREA),
        lower=LOWER,
        upper=UPPER,
        relative_threshold=relative_threshold,
        ignore_regions=regions,
    )
    f1 = _frame_with_blocks((20, 60, 50, 90))
    f2 = _frame_with_blocks((70, 60, 100, 90))

    assert (await detector.detect(f1))[0] is False
    fire, _ = await detector.detect(f2)
    assert fire is True


@pytest.mark.asyncio
async def test_area_relative_ignores_static_warm_area_inside_ignore_region() -> None:
    """Static warm pixels inside ignored region must not inflate the warm denominator."""
    regions = [(0.5, 0.0, 1.0, 1.0)]
    # Large static warm block on the right (inside ignored region) + small moving flame on the left.
    f1 = _frame_with_blocks((20, 80, 44, 104), (170, 20, 310, 220))
    f2 = _frame_with_blocks((60, 80, 84, 104), (170, 20, 310, 220))

    unmasked = CPUFireDetector(margin=100, lower=LOWER, upper=UPPER, relative_threshold=0.23)
    masked = CPUFireDetector(margin=100, lower=LOWER, upper=UPPER, relative_threshold=0.23, ignore_regions=regions)

    await unmasked.detect(f1)
    await masked.detect(f1)

    assert (await unmasked.detect(f2))[0] is False  # diluted by huge static warm region
    assert (await masked.detect(f2))[0] is True  # ignored region excluded from warm denominator


@pytest.mark.asyncio
async def test_cpu_detector_rebuilds_keep_mask_on_resolution_change() -> None:
    """Keep mask must rescale when frame resolution changes mid-stream."""
    detector = CPUFireDetector(
        margin=100,
        lower=LOWER,
        upper=UPPER,
        relative_threshold=0.23,
        ignore_regions=[(0.5, 0.0, 1.0, 1.0)],
    )
    await detector.detect(_frame_with_blocks((180, 60, 220, 100), size=(240, 320)))
    assert detector._keep_mask_shape == (240, 320)

    # Double resolution: moving flame on right half must still be masked out.
    await detector.detect(_frame_with_blocks((360, 120, 440, 200), size=(480, 640)))
    assert detector._keep_mask_shape == (480, 640)
    fire, _ = await detector.detect(_frame_with_blocks((460, 120, 540, 200), size=(480, 640)))
    assert fire is False


@pytest.mark.asyncio
async def test_cpu_detector_empty_ignore_regions_skips_mask_allocation() -> None:
    """When no ignore regions are configured, no keep mask is allocated."""
    detector = CPUFireDetector(margin=100, lower=LOWER, upper=UPPER)
    await detector.detect(_frame_with_blocks((20, 20, 50, 50)))
    assert detector._keep_mask is None


@pytest.mark.skipif(not cv2.ocl.haveOpenCL(), reason="OpenCL is not available/enabled")
@pytest.mark.asyncio
async def test_opencl_detector_respects_ignore_regions() -> None:
    """OpenCL detector excludes moving warm pixels inside ignored rectangles."""
    detector = OpenCLFireDetector(
        margin=100,
        lower=LOWER,
        upper=UPPER,
        relative_threshold=0.23,
        ignore_regions=[(0.5, 0.0, 1.0, 1.0)],
    )
    assert (await detector.detect(cv2.UMat(_frame_with_blocks((180, 60, 220, 100)))))[0] is False
    assert (await detector.detect(cv2.UMat(_frame_with_blocks((230, 60, 270, 100)))))[0] is False


def test_cuda_detector_uploads_and_applies_keep_mask_mocked() -> None:
    """Verifies CUDAFireDetector uploads keep mask with (width, height) unpacking and masks color_mask_gpu."""
    uploaded: list[np.ndarray] = []

    def make_gpumat(*_args, **_kwargs):
        inst = MagicMock()
        inst.upload.side_effect = lambda arr: uploaded.append(arr.copy())
        return inst

    fake_frame = MagicMock()
    fake_frame.size.return_value = (320, 240)
    fake_h = MagicMock()
    fake_h.size.return_value = (320, 240)
    fake_channel = MagicMock()
    fake_channel.size.return_value = (320, 240)

    fake_cuda = MagicMock()
    fake_cuda.GpuMat.side_effect = make_gpumat
    fake_cuda.createGaussianFilter.return_value.apply.return_value = fake_frame
    fake_cuda.cvtColor.return_value = fake_channel
    fake_cuda.split.return_value = (fake_h, fake_channel, fake_channel)
    fake_cuda.compare.return_value = fake_channel
    fake_cuda.bitwise_and.return_value = fake_channel
    fake_cuda.countNonZero.return_value = 0

    with patch("is_goat_burning.fire_detection.detectors.cv2.cuda", fake_cuda):
        detector = CUDAFireDetector(
            margin=100,
            lower=LOWER,
            upper=UPPER,
            ignore_regions=[(0.5, 0.0, 1.0, 1.0)],
        )
        detector._detect_logic(fake_frame)

    assert len(uploaded) == 1
    assert uploaded[0].shape == (240, 320)
    assert (uploaded[0][:, 160:] == 0).all()
    assert (uploaded[0][:, :160] == MAX_PIXEL_VALUE).all()
    assert detector._keep_mask_gpu is not None
    # One bitwise_and call must combine color_mask_gpu with _keep_mask_gpu.
    assert any(detector._keep_mask_gpu in call.args for call in fake_cuda.bitwise_and.call_args_list)


def test_factory_forwards_ignore_regions() -> None:
    """Verifies _create_local_detector and create_fire_detector forward settings.fire_detection_ignore_regions."""
    regions = [(0.0, 0.7, 0.3, 1.0)]
    with patch("is_goat_burning.fire_detection.detectors.settings") as mock_settings:
        mock_settings.fire_detection_mode = "area_relative"
        mock_settings.area_relative_threshold = 0.23
        mock_settings.motion_detection_threshold = 25
        mock_settings.fire_detection_ignore_regions = regions
        mock_settings.open_cl = False
        mock_settings.cuda = False
        mock_settings.detection_strategy = "classic"

        assert _create_local_detector(10, LOWER, UPPER).ignore_regions == tuple(regions)
        assert create_fire_detector(10, LOWER, UPPER).ignore_regions == tuple(regions)
