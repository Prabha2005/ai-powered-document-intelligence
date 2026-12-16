"""Orchestration for preprocessing, OCR, and prescription extraction."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from app.ocr.tesseract_engine import TesseractOCREngine
from app.preprocessing.image_preprocessor import (
    ImageLoadError,
    ImagePreprocessingError,
    ImagePreprocessor,
)
from app.schemas.prescription import PrescriptionExtraction
from app.services.prescription_extractor import PrescriptionExtractor


class PrescriptionPipelineError(RuntimeError):
    """Raised when the pipeline cannot prepare an image for OCR."""


class PrescriptionPipeline:
    """Coordinate image preprocessing, Tesseract OCR, and field extraction."""

    def __init__(
        self,
        preprocessor: ImagePreprocessor | None = None,
        ocr_engine: TesseractOCREngine | None = None,
        extractor: PrescriptionExtractor | None = None,
    ) -> None:
        """Create a pipeline, using the project components by default."""
        self.preprocessor = (
            preprocessor if preprocessor is not None else ImagePreprocessor()
        )
        self.ocr_engine = (
            ocr_engine if ocr_engine is not None else TesseractOCREngine()
        )
        self.extractor = extractor if extractor is not None else PrescriptionExtractor()

    def process(self, image_path: str | Path) -> PrescriptionExtraction:
        """Preprocess an image, recognize its text, and extract prescription fields.

        Args:
            image_path: Path to the source document image.

        Returns:
            A validated prescription extraction model.

        Raises:
            ImageLoadError: If the input image is missing or unreadable.
            ImagePreprocessingError: If the input cannot be preprocessed.
            PrescriptionPipelineError: If the processed image cannot be staged for OCR.
            RuntimeError: If Tesseract fails (as raised by the OCR engine).
            ValueError: If OCR text is invalid or contains duplicate field labels.
        """
        processed_image = self.preprocessor.preprocess(image_path)
        with TemporaryDirectory(prefix="prescription-ocr-") as temporary_directory:
            processed_path = Path(temporary_directory) / "processed.png"
            try:
                saved = cv2.imwrite(str(processed_path), processed_image)
            except (cv2.error, OSError) as error:
                raise PrescriptionPipelineError(
                    "Unable to save the preprocessed image for OCR."
                ) from error
            if not saved:
                raise PrescriptionPipelineError(
                    "Unable to save the preprocessed image for OCR."
                )

            ocr_text = self.ocr_engine.extract_text(processed_path)

        return self.extractor.extract(ocr_text)
