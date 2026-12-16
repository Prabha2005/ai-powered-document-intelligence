"""Real OCR integration tests using synthetic prescription images."""

from pathlib import Path

import cv2
import numpy as np

from app.ocr.tesseract_engine import TesseractOCREngine
from app.preprocessing.image_preprocessor import ImagePreprocessor
from app.schemas.prescription import PrescriptionExtraction
from app.services.prescription_extractor import PrescriptionExtractor
from app.services.prescription_pipeline import PrescriptionPipeline

EXPECTED_FIELDS = {
    "patient_name": "JOHN DOE",
    "medication": "PARACETAMOL",
    "dosage": "500 MG",
}


def create_synthetic_prescription(path: Path, rotation_degrees: float = 0) -> Path:
    """Render the required synthetic fields and optionally rotate the document."""
    image = np.full((900, 1600, 3), 255, dtype=np.uint8)
    lines = (
        ("PATIENT NAME: JOHN DOE", 280),
        ("MEDICATION: PARACETAMOL", 460),
        ("DOSAGE: 500 MG", 640),
    )
    for text, baseline in lines:
        cv2.putText(
            image,
            text,
            (100, baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.0,
            (0, 0, 0),
            4,
            lineType=cv2.LINE_AA,
        )

    if rotation_degrees:
        height, width = image.shape[:2]
        rotation = cv2.getRotationMatrix2D(
            (width / 2.0, height / 2.0), rotation_degrees, 1.0
        )
        image = cv2.warpAffine(
            image,
            rotation,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

    image_path = path / f"synthetic-prescription-{rotation_degrees:g}.png"
    assert cv2.imwrite(str(image_path), image)
    return image_path


def create_real_pipeline() -> PrescriptionPipeline:
    """Construct the pipeline from its real preprocessing, OCR, and extraction components."""
    return PrescriptionPipeline(
        preprocessor=ImagePreprocessor(),
        ocr_engine=TesseractOCREngine(language="eng"),
        extractor=PrescriptionExtractor(),
    )


def assert_extracted_fields(result: PrescriptionExtraction) -> None:
    assert isinstance(result, PrescriptionExtraction)
    assert result.patient_name == EXPECTED_FIELDS["patient_name"]
    assert result.medication == EXPECTED_FIELDS["medication"]
    assert result.dosage == EXPECTED_FIELDS["dosage"]


def test_real_pipeline_extracts_synthetic_prescription_fields(
    tmp_path: Path,
) -> None:
    image_path = create_synthetic_prescription(tmp_path)

    result = create_real_pipeline().process(image_path)

    assert_extracted_fields(result)


def test_real_pipeline_extracts_fields_from_moderately_rotated_image(
    tmp_path: Path,
) -> None:
    image_path = create_synthetic_prescription(tmp_path, rotation_degrees=5)

    result = create_real_pipeline().process(image_path)

    assert_extracted_fields(result)
