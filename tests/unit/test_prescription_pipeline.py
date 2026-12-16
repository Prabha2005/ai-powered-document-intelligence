"""Tests for end-to-end prescription pipeline orchestration."""

from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest
import pytesseract

from app.ocr.tesseract_engine import TesseractOCRError
from app.preprocessing.image_preprocessor import ImageLoadError
from app.schemas.prescription import PrescriptionExtraction
from app.services.prescription_extractor import PrescriptionExtractor
from app.services.prescription_pipeline import PrescriptionPipeline

OCR_TEXT = (
    "PATIENT NAME: JOHN DOE\n"
    "MEDICATION: PARACETAMOL\n"
    "DOSAGE: 500 MG"
)


def create_synthetic_image(path: Path) -> Path:
    """Create a simple synthetic document image for pipeline tests."""
    image = np.full((120, 240, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        "SYNTHETIC",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        2,
    )
    assert cv2.imwrite(str(path), image)
    return path


def test_process_runs_preprocessing_ocr_and_extraction(
    tmp_path: Path,
) -> None:
    image_path = create_synthetic_image(tmp_path / "synthetic.png")
    pipeline = PrescriptionPipeline()

    with patch(
        "app.ocr.tesseract_engine.pytesseract.image_to_string",
        return_value=OCR_TEXT,
    ) as ocr_call:
        result = pipeline.process(image_path)

    assert isinstance(result, PrescriptionExtraction)
    assert result.document_type == "prescription"
    assert result.patient_name == "JOHN DOE"
    assert result.medication == "PARACETAMOL"
    assert result.dosage == "500 MG"
    ocr_call.assert_called_once()
    processed_pillow_image = ocr_call.call_args.args[0]
    assert processed_pillow_image.size == (480, 240)
    assert ocr_call.call_args.kwargs["lang"] == "eng"


def test_process_passes_recognized_text_to_extractor(
    tmp_path: Path,
) -> None:
    image_path = create_synthetic_image(tmp_path / "synthetic.png")
    extractor = Mock(wraps=PrescriptionExtractor())
    pipeline = PrescriptionPipeline(extractor=extractor)

    with patch(
        "app.ocr.tesseract_engine.pytesseract.image_to_string",
        return_value=OCR_TEXT,
    ):
        pipeline.process(image_path)

    extractor.extract.assert_called_once_with(OCR_TEXT)


@pytest.mark.parametrize("image_state", ["missing", "unreadable"])
def test_process_propagates_missing_or_unreadable_image(
    tmp_path: Path, image_state: str
) -> None:
    image_path = tmp_path / "document.png"
    if image_state == "unreadable":
        image_path.write_bytes(b"not an image")

    with pytest.raises(ImageLoadError):
        PrescriptionPipeline().process(image_path)


def test_process_propagates_tesseract_failure(tmp_path: Path) -> None:
    image_path = create_synthetic_image(tmp_path / "synthetic.png")
    pipeline = PrescriptionPipeline()
    tesseract_error = pytesseract.pytesseract.TesseractError(1, "OCR failed")

    with (
        patch(
            "app.ocr.tesseract_engine.pytesseract.image_to_string",
            side_effect=tesseract_error,
        ),
        pytest.raises(TesseractOCRError, match="Tesseract failed"),
    ):
        pipeline.process(image_path)


def test_process_propagates_duplicate_label_extraction_failure(
    tmp_path: Path,
) -> None:
    image_path = create_synthetic_image(tmp_path / "synthetic.png")
    pipeline = PrescriptionPipeline()
    duplicate_text = "PATIENT NAME: JOHN DOE\nPATIENT NAME:"

    with (
        patch(
            "app.ocr.tesseract_engine.pytesseract.image_to_string",
            return_value=duplicate_text,
        ),
        pytest.raises(ValueError, match="patient_name"),
    ):
        pipeline.process(image_path)
