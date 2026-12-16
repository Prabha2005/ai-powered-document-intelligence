"""Prescription document upload and extraction routes."""

import anyio
from pathlib import Path
from typing import Any
from tempfile import NamedTemporaryFile, TemporaryDirectory

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.api.admission import PipelineAdmission, PipelineAdmissionWaitTimeout
from app.api.dependencies import (
    get_pipeline_admission,
    get_prescription_pipeline,
)
from app.ocr.tesseract_engine import (
    ImageReadError,
    TesseractOCREngine,
    TesseractOCRError,
    UnsupportedImageFormatError,
)
from app.preprocessing.image_preprocessor import (
    ImageLoadError,
    ImagePreprocessingError,
)
from app.core.logging import log_application_event
from app.schemas.prescription import ErrorResponse, PrescriptionExtraction
from app.services.prescription_pipeline import (
    PrescriptionPipeline,
    PrescriptionPipelineError,
)

MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 10_000_000
UPLOAD_CHUNK_SIZE = 64 * 1024


class ValidationErrorItem(BaseModel):
    """FastAPI request-validation error item."""

    loc: list[str | int] = Field(description="Location of the invalid request value.")
    msg: str = Field(description="Human-readable validation message.")
    type: str = Field(description="FastAPI or Pydantic validation error type.")
    input: Any = Field(description="Invalid request value, where available.")


class HTTPValidationError(BaseModel):
    """FastAPI request-validation error response."""

    detail: list[ValidationErrorItem]

_FORMAT_SUFFIXES = {
    "BMP": ".bmp",
    "GIF": ".gif",
    "JPEG": ".jpg",
    "PNG": ".png",
    "TIFF": ".tiff",
    "WEBP": ".webp",
}

router = APIRouter(tags=["prescriptions"])


async def _stage_upload(upload: UploadFile, directory: str) -> Path:
    """Copy an upload to a generated path while enforcing the byte limit."""
    total_bytes = 0
    with NamedTemporaryFile(
        mode="wb",
        prefix="prescription-",
        suffix=".upload",
        dir=directory,
        delete=False,
    ) as staged_file:
        staged_path = Path(staged_file.name)
        while chunk := await upload.read(UPLOAD_CHUNK_SIZE):
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_SIZE_BYTES:
                log_application_event(
                    event="request_failed",
                    stage="upload_staging",
                    outcome="rejected",
                    status_code=413,
                    exception_type="HTTPException",
                )
                raise HTTPException(
                    status_code=413,
                    detail="Upload exceeds the 10 MiB size limit.",
                )
            staged_file.write(chunk)

    if total_bytes == 0:
        log_application_event(
            event="request_failed",
            stage="upload_staging",
            outcome="rejected",
            status_code=400,
            exception_type="HTTPException",
        )
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return staged_path


def _validate_image_content(image_path: Path) -> str:
    """Decode the staged file and allow only formats supported by Tesseract."""
    try:
        with Image.open(image_path) as image:
            image_format = image.format
            if image_format not in TesseractOCREngine.SUPPORTED_FORMATS:
                log_application_event(
                    event="request_failed",
                    stage="image_validation",
                    outcome="rejected",
                    status_code=415,
                    exception_type="HTTPException",
                )
                raise HTTPException(
                    status_code=415,
                    detail="Uploaded image format is not supported.",
                )
            width, height = image.size
            if width * height > MAX_IMAGE_PIXELS:
                log_application_event(
                    event="request_failed",
                    stage="image_validation",
                    outcome="rejected",
                    status_code=400,
                    exception_type="HTTPException",
                )
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded image dimensions exceed the supported limit.",
                )
            image.verify()

        with Image.open(image_path) as image:
            image.load()
    except HTTPException:
        raise
    except Image.DecompressionBombError as error:
        log_application_event(
            event="request_failed",
            stage="image_validation",
            outcome="rejected",
            status_code=400,
            exception_type="Image.DecompressionBombError",
        )
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image.",
        ) from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        exception_type = (
            "UnidentifiedImageError"
            if isinstance(error, UnidentifiedImageError)
            else "OSError"
            if isinstance(error, OSError)
            else "SyntaxError"
            if isinstance(error, SyntaxError)
            else "ValueError"
        )
        log_application_event(
            event="request_failed",
            stage="image_validation",
            outcome="rejected",
            status_code=400,
            exception_type=exception_type,
        )
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image.",
        ) from error

    return image_format


def _is_duplicate_label_error(error: ValueError) -> bool:
    return str(error).startswith("Duplicate labels for field ")


@router.post(
    "/prescriptions/extract",
    summary="Extract prescription fields from an uploaded image",
    operation_id="extract_prescription",
    response_model=PrescriptionExtraction,
    description=(
        "Uploads one prescription image and stages it temporarily for processing. "
        "The image is preprocessed, text is recognized with Tesseract OCR, and "
        "prescription fields are extracted by a rule-based extractor. Missing "
        "fields are returned as null. Uploads and intermediate files are temporary "
        "and no persistent document storage is provided. This API does not perform "
        "clinical or medication-safety validation."
    ),
    responses={
        400: {
            "model": ErrorResponse,
            "description": "The upload is empty, unreadable or corrupt, or has dimensions exceeding 10,000,000 pixels.",
        },
        413: {
            "model": ErrorResponse,
            "description": "The upload exceeds the 10 MiB endpoint staging limit enforced while copying the parsed upload.",
        },
        415: {
            "model": ErrorResponse,
            "description": "The decoded image format is unsupported.",
        },
        422: {
            "model": ErrorResponse | HTTPValidationError,
            "description": "The multipart request upload is missing or invalid, or extracted fields are duplicate or invalid.",
        },
        503: {
            "model": ErrorResponse,
            "description": (
                "Tesseract OCR processing or pipeline capacity is temporarily "
                "unavailable."
            ),
        },
        500: {
            "model": ErrorResponse,
            "description": "An expected document-processing failure occurred.",
        },
    },
)
async def extract_prescription(
    file: UploadFile = File(
        ...,
        description=(
            "Required multipart file field named 'file'. Upload a BMP, GIF, JPEG, "
            "PNG, TIFF, or WebP image. The endpoint staging limit is 10 MiB and "
            "the maximum image dimensions are 10,000,000 pixels by pixel count. "
            "PDFs are not supported."
        ),
    ),
    pipeline: PrescriptionPipeline = Depends(get_prescription_pipeline),
    admission: PipelineAdmission | None = Depends(get_pipeline_admission),
) -> PrescriptionExtraction:
    """Validate an uploaded image and pass it to the existing pipeline."""
    reservation_acquired = False
    try:
        if admission is not None:
            reservation_acquired = admission.try_reserve()
            if not reservation_acquired:
                log_application_event(
                    event="request_failed",
                    stage="admission_control",
                    outcome="rejected",
                    status_code=503,
                    exception_type="HTTPException",
                    reason="capacity_full",
                )
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Document processing is temporarily at capacity. "
                        "Please retry shortly."
                    ),
                )

        with TemporaryDirectory(prefix="prescription-api-") as temporary_directory:
            staged_path = await _stage_upload(file, temporary_directory)
            image_format = await run_in_threadpool(
                _validate_image_content, staged_path
            )
            suffix = _FORMAT_SUFFIXES[image_format]
            image_path = staged_path.with_suffix(suffix)
            staged_path.replace(image_path)

            try:
                if admission is None:
                    log_application_event(
                        event="processing_started",
                        stage="pipeline",
                        outcome="started",
                    )
                    result = await run_in_threadpool(
                        pipeline.process, image_path
                    )
                else:
                    async with admission.active_slot():
                        log_application_event(
                            event="processing_started",
                            stage="pipeline",
                            outcome="started",
                        )
                        with anyio.CancelScope(shield=True):
                            result = await run_in_threadpool(
                                pipeline.process, image_path
                            )
            except PipelineAdmissionWaitTimeout as error:
                log_application_event(
                    event="request_failed",
                    stage="admission_control",
                    outcome="rejected",
                    status_code=503,
                    exception_type="HTTPException",
                    reason="wait_timeout",
                )
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Document processing is temporarily at capacity. "
                        "Please retry shortly."
                    ),
                ) from error
            except UnsupportedImageFormatError as error:
                log_application_event(
                    event="request_failed",
                    stage="ocr",
                    outcome="rejected",
                    status_code=415,
                    exception_type="UnsupportedImageFormatError",
                )
                raise HTTPException(
                    status_code=415,
                    detail="Uploaded image format is not supported.",
                ) from error
            except (ImageLoadError, ImagePreprocessingError) as error:
                log_application_event(
                    event="request_failed",
                    stage="preprocessing",
                    outcome="rejected",
                    status_code=400,
                    exception_type=(
                        "ImageLoadError"
                        if isinstance(error, ImageLoadError)
                        else "ImagePreprocessingError"
                    ),
                )
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is not a readable image.",
                ) from error
            except ImageReadError as error:
                log_application_event(
                    event="request_failed",
                    stage="image_validation",
                    outcome="rejected",
                    status_code=400,
                    exception_type="ImageReadError",
                )
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file is not a readable image.",
                ) from error
            except TesseractOCRError as error:
                log_application_event(
                    event="request_failed",
                    stage="ocr",
                    outcome="rejected",
                    status_code=503,
                    exception_type="TesseractOCRError",
                )
                raise HTTPException(
                    status_code=503,
                    detail="OCR processing is temporarily unavailable.",
                ) from error
            except PrescriptionPipelineError as error:
                log_application_event(
                    event="request_failed",
                    stage="pipeline",
                    outcome="failed",
                    status_code=500,
                    exception_type="PrescriptionPipelineError",
                )
                raise HTTPException(
                    status_code=500,
                    detail="Document processing failed.",
                ) from error
            except ValueError as error:
                detail = (
                    "Document contains duplicate prescription labels; "
                    "ambiguous fields cannot be extracted."
                    if _is_duplicate_label_error(error)
                    else "Document text could not be interpreted as a prescription."
                )
                log_application_event(
                    event="request_failed",
                    stage="extraction",
                    outcome="rejected",
                    status_code=422,
                    exception_type="ValueError",
                )
                raise HTTPException(status_code=422, detail=detail) from error

            log_application_event(
                event="processing_completed",
                stage="pipeline",
                outcome="success",
                status_code=200,
            )
            return result
    finally:
        try:
            with anyio.CancelScope(shield=True):
                await file.close()
        finally:
            if admission is not None and reservation_acquired:
                admission.release_reservation()
