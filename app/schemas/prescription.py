"""Pydantic schema for extracted prescription fields."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Health status reported by the API process."""

    status: str = Field(
        description="Application process health status.",
        json_schema_extra={"example": "ok"},
    )


class ErrorResponse(BaseModel):
    """Safe error detail returned by the prescription API."""

    detail: str = Field(
        description="Safe explanation of the request or processing failure.",
        json_schema_extra={"example": "Uploaded image format is not supported."},
    )


class PrescriptionExtraction(BaseModel):
    """Validated structured information extracted from a prescription."""

    model_config = ConfigDict(str_strip_whitespace=True)

    document_type: Literal["prescription"] = Field(
        description="Document type; currently always 'prescription'.",
        json_schema_extra={"example": "prescription"},
    )
    patient_name: str | None = Field(
        default=None,
        min_length=1,
        description="Extracted patient name, or null when it could not be extracted.",
        json_schema_extra={"example": "JOHN DOE"},
    )
    medication: str | None = Field(
        default=None,
        min_length=1,
        description="Extracted medication, or null when it could not be extracted.",
        json_schema_extra={"example": "PARACETAMOL"},
    )
    dosage: str | None = Field(
        default=None,
        min_length=1,
        description="Extracted dosage, or null when it could not be extracted.",
        json_schema_extra={"example": "500 MG"},
    )
