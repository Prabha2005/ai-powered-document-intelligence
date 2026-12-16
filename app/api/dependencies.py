"""FastAPI dependencies for application services."""

from fastapi import Request

from app.api.admission import PipelineAdmission
from app.services.prescription_pipeline import PrescriptionPipeline


def get_prescription_pipeline(request: Request) -> PrescriptionPipeline:
    """Return the pipeline instance configured on the application."""
    return request.app.state.prescription_pipeline


def get_pipeline_admission(request: Request) -> PipelineAdmission | None:
    """Return the optional process-local pipeline admission controller."""
    return request.app.state.pipeline_admission
