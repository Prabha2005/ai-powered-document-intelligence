"""Rule-based extraction of prescription fields from OCR text."""

import re

from app.schemas.prescription import PrescriptionExtraction
from app.services.prescription_label_normalizer import normalize_prescription_labels


class PrescriptionExtractor:
    """Extract explicitly labeled prescription values from OCR text."""

    @staticmethod
    def _extract_value(
        ocr_text: str, field_name: str, label_pattern: str
    ) -> str | None:
        pattern = rf"^[ \t]*{label_pattern}[ \t]*:[ \t]*(?P<value>[^\r\n]*)\r?$"
        matches = list(
            re.finditer(pattern, ocr_text, flags=re.IGNORECASE | re.MULTILINE)
        )
        if len(matches) > 1:
            raise ValueError(f"Duplicate labels for field '{field_name}' are not allowed.")
        if not matches:
            return None
        value = matches[0].group("value").strip()
        return value or None

    def extract(self, ocr_text: str) -> PrescriptionExtraction:
        """Extract patient, medication, and dosage fields from labeled lines.

        Each value is taken only from the same line as its complete field label.
        Missing or blank values are left as ``None`` rather than inferred.

        Raises:
            ValueError: If OCR input is not a non-empty string.
            ValueError: If a field label appears more than once.
        """
        if not isinstance(ocr_text, str) or not ocr_text.strip():
            raise ValueError("OCR text must be a non-empty string.")

        normalized_ocr_text = normalize_prescription_labels(ocr_text)
        return PrescriptionExtraction(
            document_type="prescription",
            patient_name=self._extract_value(
                normalized_ocr_text, "patient_name", r"PATIENT[ \t]+NAME"
            ),
            medication=self._extract_value(
                normalized_ocr_text, "medication", r"MEDICATION"
            ),
            dosage=self._extract_value(
                normalized_ocr_text, "dosage", r"DOSAGE"
            ),
        )
