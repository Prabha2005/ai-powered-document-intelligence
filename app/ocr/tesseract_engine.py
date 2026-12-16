"""Tesseract OCR engine for local image files."""

import math
import subprocess
from numbers import Real
from pathlib import Path

import pytesseract
from PIL import Image, UnidentifiedImageError

DEFAULT_TESSERACT_TIMEOUT_SECONDS = 30.0
TESSERACT_READINESS_TIMEOUT_SECONDS = 5.0


class UnsupportedImageFormatError(ValueError):
    """Raised when an image path or image encoding is not supported."""


class ImageReadError(ValueError):
    """Raised when an image file cannot be decoded."""


class TesseractOCRError(RuntimeError):
    """Raised when Tesseract cannot complete OCR."""


class TesseractReadinessError(RuntimeError):
    """Raised when Tesseract cannot satisfy the engine readiness check."""


class TesseractOCREngine:
    """Extract text from image files using Tesseract OCR."""

    SUPPORTED_EXTENSIONS = frozenset(
        {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
    )
    SUPPORTED_FORMATS = frozenset({"BMP", "GIF", "JPEG", "PNG", "TIFF", "WEBP"})

    def __init__(
        self,
        language: str = "eng",
        timeout: float = DEFAULT_TESSERACT_TIMEOUT_SECONDS,
    ) -> None:
        """Create an engine configured with a Tesseract language code."""
        normalized_language = language.strip()
        if not normalized_language:
            raise ValueError("Tesseract language must not be empty.")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, Real)
            or not math.isfinite(float(timeout))
            or float(timeout) <= 0
        ):
            raise ValueError(
                "Tesseract timeout must be a finite positive number."
            )
        self.language = normalized_language
        self.timeout = float(timeout)

    def check_readiness(self) -> None:
        """Verify the configured Tesseract executable and language are available."""
        try:
            result = subprocess.run(
                [
                    pytesseract.pytesseract.tesseract_cmd,
                    "--list-langs",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=TESSERACT_READINESS_TIMEOUT_SECONDS,
                check=False,
            )
        except FileNotFoundError:
            raise TesseractReadinessError(
                "Tesseract executable is unavailable."
            ) from None
        except subprocess.TimeoutExpired:
            raise TesseractReadinessError(
                "Tesseract readiness probe timed out."
            ) from None
        except Exception:
            raise TesseractReadinessError(
                "Tesseract readiness probe failed."
            ) from None

        if result.returncode != 0:
            raise TesseractReadinessError(
                "Tesseract readiness probe failed."
            )

        available_languages = {
            language.strip()
            for language in (result.stdout or "").splitlines()
        }
        required_languages = self.language.split("+")
        if not all(language in available_languages for language in required_languages):
            raise TesseractReadinessError(
                "Required Tesseract language data is unavailable."
            )

    def extract_text(self, image_path: str | Path) -> str:
        """Read an image and return the text recognized by Tesseract.

        Args:
            image_path: Path to a supported image file.

        Raises:
            FileNotFoundError: If the path does not exist.
            UnsupportedImageFormatError: If the file extension or encoding is unsupported.
            ImageReadError: If Pillow cannot decode the image.
            TesseractOCRError: If Tesseract fails to process the image.
        """
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"Image path is not a file: {path}")
        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise UnsupportedImageFormatError(
                f"Unsupported image extension '{path.suffix or '<none>'}'."
            )

        try:
            with Image.open(path) as image:
                if image.format not in self.SUPPORTED_FORMATS:
                    raise UnsupportedImageFormatError(
                        f"Unsupported image format '{image.format or 'unknown'}'."
                    )
                image.load()
                try:
                    return pytesseract.image_to_string(
                        image,
                        lang=self.language,
                        timeout=self.timeout,
                    )
                except (
                    pytesseract.pytesseract.TesseractError,
                    pytesseract.pytesseract.TesseractNotFoundError,
                    OSError,
                ) as error:
                    raise TesseractOCRError(
                        f"Tesseract failed to extract text from '{path}'."
                    ) from error
                except RuntimeError as error:
                    if str(error) == "Tesseract process timeout":
                        raise TesseractOCRError(
                            "Tesseract timed out while extracting text."
                        ) from error
                    raise
        except (UnidentifiedImageError, OSError) as error:
            raise ImageReadError(f"Unable to read image file '{path}'.") from error
