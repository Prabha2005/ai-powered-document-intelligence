"""Tests for rule-based prescription information extraction."""

import pytest

from app.services.prescription_extractor import PrescriptionExtractor
from app.services.prescription_label_normalizer import normalize_prescription_labels


@pytest.fixture
def extractor() -> PrescriptionExtractor:
    return PrescriptionExtractor()


def test_extracts_labeled_fields_case_insensitively(
    extractor: PrescriptionExtractor,
) -> None:
    result = extractor.extract(
        "patient name \t :  Jane Doe  \r\n"
        "Medication: Paracetamol\r\n"
        "DOSAGE : 500 MG"
    )

    assert result.document_type == "prescription"
    assert result.patient_name == "Jane Doe"
    assert result.medication == "Paracetamol"
    assert result.dosage == "500 MG"


def test_missing_fields_remain_none(extractor: PrescriptionExtractor) -> None:
    result = extractor.extract("PATIENT NAME: John Doe\nNo other labeled fields.")

    assert result.patient_name == "John Doe"
    assert result.medication is None
    assert result.dosage is None


def test_values_are_limited_to_their_labeled_line(
    extractor: PrescriptionExtractor,
) -> None:
    result = extractor.extract("PATIENT NAME:\nJane Doe\nMEDICATION:\nParacetamol")

    assert result.patient_name is None
    assert result.medication is None


def test_partial_or_unrelated_labels_are_not_matched(
    extractor: PrescriptionExtractor,
) -> None:
    result = extractor.extract(
        "PREVIOUS PATIENT NAME: Someone Else\n"
        "PATIENT NAME EXTRA: Someone Else\n"
        "MEDICATIONS: Other drug\n"
        "DOSAGE INFORMATION: Other amount"
    )

    assert result.patient_name is None
    assert result.medication is None
    assert result.dosage is None


@pytest.mark.parametrize(
    ("label", "canonical_label"),
    [
        ("PATIENT NAME", "PATIENT NAME"),
        ("PATIENT", "PATIENT NAME"),
        ("MEDICATION", "MEDICATION"),
        ("DRUG", "MEDICATION"),
        ("DOSAGE", "DOSAGE"),
        ("STRENGTH", "DOSAGE"),
    ],
)
def test_normalizer_accepts_only_the_six_configured_labels(
    label: str, canonical_label: str
) -> None:
    source = f" \t{label} \t:  original value\r\n"

    assert normalize_prescription_labels(source) == (
        f" \t{canonical_label} \t:  original value\r\n"
    )


def test_normalizer_handles_case_variations_and_preserves_line_endings() -> None:
    source = (
        "\tpatient name: Gamma\r\n"
        "  dRuG \t:  Amoxicillin\r"
        "STrength: 250 MG\n"
        "Narrative PATIENT: unchanged\r\n"
    )

    assert normalize_prescription_labels(source) == (
        "\tPATIENT NAME: Gamma\r\n"
        "  MEDICATION \t:  Amoxicillin\r"
        "DOSAGE: 250 MG\n"
        "Narrative PATIENT: unchanged\r\n"
    )


@pytest.mark.parametrize(
    "line",
    [
        "PATIENT NAME HISTORY: value",
        "PATIENT NAME EXTRA: value",
        "PATIENTS: value",
        "MEDICATIONS: value",
        "DRUGS: value",
        "DOSAGE INFORMATION: value",
        "STRENGTH INFORMATION: value",
        "Narrative PATIENT: value",
    ],
)
def test_normalizer_leaves_near_miss_and_prose_labels_unchanged(line: str) -> None:
    assert normalize_prescription_labels(line) == line


def test_rule_extractor_maps_all_alternative_labels(extractor: PrescriptionExtractor) -> None:
    result = extractor.extract(
        "\tpatient: SYNTHETIC PATIENT GAMMA\r\n"
        "  DRUG: AMOXICILLIN\n"
        "STRENGTH: 250 MG"
    )

    assert result.patient_name == "SYNTHETIC PATIENT GAMMA"
    assert result.medication == "AMOXICILLIN"
    assert result.dosage == "250 MG"


@pytest.mark.parametrize(
    ("field", "ocr_text"),
    [
        ("patient_name", "PATIENT NAME: GAMMA\nPATIENT: DELTA"),
        ("medication", "MEDICATION: AMOXICILLIN\nDRUG: AMOXICILLIN"),
        ("dosage", "DOSAGE: 250 MG\nSTRENGTH: 250 MG"),
    ],
)
def test_canonical_and_alternative_duplicates_are_rejected(
    extractor: PrescriptionExtractor, field: str, ocr_text: str
) -> None:
    with pytest.raises(ValueError, match=field):
        extractor.extract(ocr_text)


def test_blank_and_populated_alternative_duplicate_is_rejected(
    extractor: PrescriptionExtractor,
) -> None:
    with pytest.raises(ValueError, match="dosage"):
        extractor.extract("DOSAGE:\nSTRENGTH: 250 MG")


@pytest.mark.parametrize(
    ("field", "ocr_text"),
    [
        (
            "patient_name",
            "PATIENT NAME: Jane Doe\npatient name:",
        ),
        (
            "medication",
            "MEDICATION:\nMedication: Paracetamol",
        ),
        (
            "dosage",
            "DOSAGE: 500 MG\nDosage:",
        ),
    ],
)
def test_duplicate_labels_raise_field_specific_error(
    extractor: PrescriptionExtractor, field: str, ocr_text: str
) -> None:
    with pytest.raises(ValueError, match=field):
        extractor.extract(ocr_text)


@pytest.mark.parametrize("ocr_text", ["", " \t\r\n "])
def test_rejects_empty_or_whitespace_only_input(
    extractor: PrescriptionExtractor, ocr_text: str
) -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        extractor.extract(ocr_text)


@pytest.mark.parametrize("ocr_text", [None, 42, b"PATIENT NAME: Jane Doe"])
def test_rejects_non_string_input(
    extractor: PrescriptionExtractor, ocr_text: object
) -> None:
    with pytest.raises(ValueError, match="non-empty string"):
        extractor.extract(ocr_text)  # type: ignore[arg-type]
