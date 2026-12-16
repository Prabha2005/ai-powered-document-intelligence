
import pytest
from pydantic import ValidationError

from app.schemas.prescription import PrescriptionExtraction


def test_valid_complete_prescription():
    result = PrescriptionExtraction(
        document_type="prescription",
        patient_name="JOHN DOE",
        medication="PARACETAMOL",
        dosage="500 MG",
    )

    assert result.document_type == "prescription"
    assert result.patient_name == "JOHN DOE"
    assert result.medication == "PARACETAMOL"
    assert result.dosage == "500 MG"


def test_optional_fields_default_to_none():
    result = PrescriptionExtraction(document_type="prescription")

    assert result.patient_name is None
    assert result.medication is None
    assert result.dosage is None


def test_string_whitespace_is_stripped():
    result = PrescriptionExtraction(
        document_type="prescription",
        patient_name="  JOHN DOE  ",
        medication=" PARACETAMOL ",
        dosage=" 500 MG ",
    )

    assert result.patient_name == "JOHN DOE"
    assert result.medication == "PARACETAMOL"
    assert result.dosage == "500 MG"


@pytest.mark.parametrize("field", ["patient_name", "medication", "dosage"])
@pytest.mark.parametrize("value", ["", "   "])
def test_empty_or_whitespace_only_fields_are_rejected(field, value):
    with pytest.raises(ValidationError):
        PrescriptionExtraction(
            document_type="prescription",
            **{field: value},
        )


def test_invalid_document_type_is_rejected():
    with pytest.raises(ValidationError):
        PrescriptionExtraction(document_type="clinical_form")


def test_missing_document_type_is_rejected():
    with pytest.raises(ValidationError):
        PrescriptionExtraction()
