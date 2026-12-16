"""Small application logging setup and request-ID log context."""

import logging
from typing import Literal

REQUEST_ID_FILTER_ATTRIBUTE = "request_id"

ApplicationEvent = Literal[
    "processing_started",
    "processing_completed",
    "request_failed",
    "unexpected_failure",
]
ProcessingStage = Literal[
    "upload_staging",
    "image_validation",
    "preprocessing",
    "ocr",
    "extraction",
    "pipeline",
    "admission_control",
    "api",
    "request_validation",
]
ProcessingOutcome = Literal[
    "started",
    "success",
    "rejected",
    "failed",
]
ExceptionType = Literal[
    "HTTPException",
    "Image.DecompressionBombError",
    "UnidentifiedImageError",
    "OSError",
    "SyntaxError",
    "ValueError",
    "UnsupportedImageFormatError",
    "ImageReadError",
    "ImageLoadError",
    "ImagePreprocessingError",
    "TesseractOCRError",
    "PrescriptionPipelineError",
    "RuntimeError",
    "RequestValidationError",
    "UnexpectedException",
]
AdmissionReason = Literal["capacity_full", "wait_timeout"]


class RequestIdFilter(logging.Filter):
    """Ensure application log records always contain a request ID field."""

    def filter(self, record: logging.LogRecord) -> bool:
        from app.api.middleware import get_request_id

        current_request_id = get_request_id()
        record.request_id = (
            current_request_id
            if current_request_id is not None
            else "-"
        )
        return True


def configure_application_logging() -> logging.Logger:
    """Configure the app logger once without replacing third-party handlers."""
    logger = logging.getLogger("app")
    logger.setLevel(logging.INFO)

    if not any(
        getattr(handler, "_document_intelligence_app_handler", False)
        for handler in logger.handlers
    ):
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s "
                "request_id=%(request_id)s %(message)s"
            )
        )
        handler.addFilter(RequestIdFilter())
        handler._document_intelligence_app_handler = True
        logger.addHandler(handler)

    logger.propagate = False
    return logger


def log_application_event(
    *,
    event: ApplicationEvent,
    stage: ProcessingStage,
    outcome: ProcessingOutcome,
    status_code: int | None = None,
    exception_type: ExceptionType | None = None,
    reason: AdmissionReason | None = None,
) -> None:
    """Emit one safe application event with fixed structured fields."""
    fields = (
        f"event={event}"
        f" stage={stage}"
        f" outcome={outcome}"
    )
    if status_code is not None:
        fields += f" status_code={status_code}"
    if exception_type is not None:
        fields += f" exception_type={exception_type}"
    if reason is not None:
        fields += f" reason={reason}"

    logger = logging.getLogger("app")
    if status_code is not None and status_code >= 500:
        logger.error(fields)
    elif status_code is not None and status_code >= 400:
        logger.warning(fields)
    else:
        logger.info(fields)
