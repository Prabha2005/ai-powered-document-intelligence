"""OpenCV image preprocessing for document OCR."""

import math
from numbers import Real
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

ImageArray = NDArray[np.uint8]


class ImagePreprocessingError(ValueError):
    """Raised when an image or preprocessing parameter is invalid."""


class ImageLoadError(ImagePreprocessingError):
    """Raised when an image file cannot be loaded."""


class ImagePreprocessor:
    """Load and prepare document images for OCR."""

    @staticmethod
    def _validate_image(image: ImageArray) -> ImageArray:
        if not isinstance(image, np.ndarray):
            raise ImagePreprocessingError("Image must be a NumPy array.")
        if image.dtype != np.uint8:
            raise ImagePreprocessingError("Image must use the uint8 data type.")
        if image.ndim == 2:
            height, width = image.shape
        elif image.ndim == 3 and image.shape[2] in (1, 3, 4):
            height, width = image.shape[:2]
        else:
            raise ImagePreprocessingError(
                "Image must be grayscale or have 1, 3, or 4 channels."
            )
        if height == 0 or width == 0:
            raise ImagePreprocessingError("Image dimensions must be non-zero.")
        return image

    def load_image(self, image_path: str | Path) -> ImageArray:
        """Load an image from disk as an 8-bit BGR NumPy array.

        Raises:
            ImageLoadError: If the path is missing, unreadable, or not an image.
        """
        path = Path(image_path)
        if not path.is_file():
            raise ImageLoadError(f"Image file does not exist or is not a file: {path}")
        try:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        except (cv2.error, OSError) as error:
            raise ImageLoadError(f"Unable to load image file: {path}") from error
        if image is None:
            raise ImageLoadError(f"Unable to load image file: {path}")
        return self._validate_image(image)

    def to_grayscale(self, image: ImageArray) -> ImageArray:
        """Convert a grayscale, BGR, or BGRA image to grayscale."""
        image = self._validate_image(image)
        if image.ndim == 2:
            return image.copy()
        if image.shape[2] == 1:
            return image[:, :, 0].copy()
        conversion = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(image, conversion)

    def remove_noise(self, image: ImageArray) -> ImageArray:
        """Reduce small image noise with a 3-by-3 median filter."""
        image = self._validate_image(image)
        return cv2.medianBlur(image, 3)

    def apply_adaptive_threshold(self, image: ImageArray) -> ImageArray:
        """Convert an image to a binary image using Gaussian adaptive thresholding."""
        grayscale = self.to_grayscale(image)
        return cv2.adaptiveThreshold(
            grayscale,
            maxValue=255,
            adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresholdType=cv2.THRESH_BINARY,
            blockSize=31,
            C=11,
        )

    def resize_image(
        self, image: ImageArray, scale_factor: float = 2.0
    ) -> ImageArray:
        """Resize an image by a positive scale factor without changing its aspect ratio."""
        image = self._validate_image(image)
        if (
            isinstance(scale_factor, bool)
            or not isinstance(scale_factor, Real)
            or not math.isfinite(scale_factor)
            or scale_factor <= 0
        ):
            raise ImagePreprocessingError("Scale factor must be a finite positive number.")

        height, width = image.shape[:2]
        dimensions = (
            max(1, round(width * scale_factor)),
            max(1, round(height * scale_factor)),
        )
        interpolation = cv2.INTER_CUBIC if scale_factor >= 1 else cv2.INTER_AREA
        return cv2.resize(image, dimensions, interpolation=interpolation)

    def deskew_image(self, image: ImageArray) -> ImageArray:
        """Correct detectable text rotation while keeping the original dimensions."""
        image = self._validate_image(image)
        grayscale = self.to_grayscale(image)
        _, foreground = cv2.threshold(
            grayscale, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )
        points = np.column_stack(np.where(foreground > 0)).astype(np.float32)
        if points.size == 0:
            return image.copy()

        angle = cv2.minAreaRect(points)[-1]
        skew_angle = 90 - angle if angle > 45 else -angle
        if abs(skew_angle) < 0.1:
            return image.copy()

        height, width = image.shape[:2]
        center = (width / 2.0, height / 2.0)
        rotation = cv2.getRotationMatrix2D(center, skew_angle, 1.0)
        border_value = (
            255
            if image.ndim == 2 or image.shape[2] == 1
            else tuple([255] * image.shape[2])
        )
        return cv2.warpAffine(
            image,
            rotation,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_value,
        )

    def preprocess(self, image_path: str | Path) -> ImageArray:
        """Load, denoise, deskew, enlarge, and binarize a document image."""
        image = self.load_image(image_path)
        grayscale = self.to_grayscale(image)
        denoised = self.remove_noise(grayscale)
        deskewed = self.deskew_image(denoised)
        resized = self.resize_image(deskewed)
        return self.apply_adaptive_threshold(resized)
