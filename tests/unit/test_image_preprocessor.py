"""Tests for document image preprocessing."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from app.preprocessing import ImageLoadError, ImagePreprocessingError, ImagePreprocessor


@pytest.fixture
def preprocessor() -> ImagePreprocessor:
    return ImagePreprocessor()


def create_document_image() -> NDArray[np.uint8]:
    image = np.full((120, 200, 3), 255, dtype=np.uint8)
    cv2.putText(image, "SAMPLE", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    return image


def test_load_image_reads_synthetic_image(
    tmp_path: Path, preprocessor: ImagePreprocessor
) -> None:
    image_path = tmp_path / "synthetic.png"
    expected = create_document_image()
    assert cv2.imwrite(str(image_path), expected)

    loaded = preprocessor.load_image(image_path)

    assert loaded.shape == expected.shape
    assert loaded.dtype == np.uint8


@pytest.mark.parametrize("filename, contents", [
    ("missing.png", None),
    ("corrupted.png", b"not an image"),
])
def test_load_image_raises_for_missing_or_unreadable_file(
    tmp_path: Path,
    preprocessor: ImagePreprocessor,
    filename: str,
    contents: bytes | None,
) -> None:
    image_path = tmp_path / filename
    if contents is not None:
        image_path.write_bytes(contents)

    with pytest.raises(ImageLoadError, match="Unable to load|does not exist"):
        preprocessor.load_image(image_path)


def test_to_grayscale_converts_without_mutating_input(
    preprocessor: ImagePreprocessor,
) -> None:
    image = create_document_image()
    original = image.copy()

    grayscale = preprocessor.to_grayscale(image)

    assert grayscale.shape == image.shape[:2]
    assert grayscale.ndim == 2
    np.testing.assert_array_equal(image, original)


def test_remove_noise_returns_same_shape_without_mutating_input(
    preprocessor: ImagePreprocessor,
) -> None:
    image = create_document_image()
    original = image.copy()

    denoised = preprocessor.remove_noise(image)

    assert denoised.shape == image.shape
    np.testing.assert_array_equal(image, original)


def test_adaptive_threshold_returns_binary_grayscale_image(
    preprocessor: ImagePreprocessor,
) -> None:
    binary = preprocessor.apply_adaptive_threshold(create_document_image())

    assert binary.ndim == 2
    assert set(np.unique(binary)).issubset({0, 255})


def test_resize_preserves_aspect_ratio_and_uses_scale_factor(
    preprocessor: ImagePreprocessor,
) -> None:
    image = np.zeros((20, 40), dtype=np.uint8)

    resized = preprocessor.resize_image(image, scale_factor=1.5)

    assert resized.shape == (30, 60)
    assert resized.shape[1] / resized.shape[0] == image.shape[1] / image.shape[0]


@pytest.mark.parametrize("scale_factor", [0, -1, float("inf"), float("nan"), True])
def test_resize_rejects_invalid_scale_factor(
    preprocessor: ImagePreprocessor, scale_factor: float
) -> None:
    with pytest.raises(ImagePreprocessingError, match="Scale factor"):
        preprocessor.resize_image(np.zeros((10, 10), dtype=np.uint8), scale_factor)


def estimate_text_angle(image: NDArray[np.uint8]) -> float:
    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, foreground = cv2.threshold(
        grayscale, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    points = np.column_stack(np.where(foreground > 0)).astype(np.float32)
    assert points.size > 0
    angle = cv2.minAreaRect(points)[-1]
    return 90 - angle if angle > 45 else -angle


def test_deskew_reduces_rotation_and_preserves_dimensions(
    preprocessor: ImagePreprocessor,
) -> None:
    image = np.full((180, 280, 3), 255, dtype=np.uint8)
    for y in (45, 80, 115):
        cv2.putText(
            image, "DOCUMENT TEXT", (25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2
        )
    rotation = cv2.getRotationMatrix2D((140, 90), 8, 1.0)
    rotated = cv2.warpAffine(image, rotation, (280, 180), borderValue=(255, 255, 255))

    corrected = preprocessor.deskew_image(rotated)

    assert corrected.shape == rotated.shape
    assert abs(estimate_text_angle(corrected)) < abs(estimate_text_angle(rotated))


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((0, 10), dtype=np.uint8),
        np.zeros((10, 10), dtype=np.float32),
        np.zeros((10, 10, 2), dtype=np.uint8),
    ],
)
def test_image_methods_reject_invalid_arrays(
    preprocessor: ImagePreprocessor, image: NDArray[np.generic]
) -> None:
    with pytest.raises(ImagePreprocessingError):
        preprocessor.to_grayscale(image)


def test_preprocess_runs_pipeline_and_returns_enlarged_binary_image(
    tmp_path: Path, preprocessor: ImagePreprocessor
) -> None:
    image_path = tmp_path / "document.png"
    assert cv2.imwrite(str(image_path), create_document_image())

    processed = preprocessor.preprocess(image_path)

    assert processed.shape == (240, 400)
    assert set(np.unique(processed)).issubset({0, 255})
