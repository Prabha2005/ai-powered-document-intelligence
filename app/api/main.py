"""FastAPI application for prescription document processing."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

from app.api.admission import PipelineAdmission
from app.api.dependencies import get_prescription_pipeline
from app.api.middleware import RequestIdMiddleware
from app.api.routes.prescriptions import router as prescriptions_router
from app.core.logging import configure_application_logging
from app.core.logging import log_application_event
from app.schemas.prescription import HealthResponse
from app.services.prescription_pipeline import PrescriptionPipeline

configure_application_logging()


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    application.state.pipeline_admission = PipelineAdmission.from_environment()
    try:
        yield
    finally:
        application.state.pipeline_admission = None


app = FastAPI(
    title="AI-Powered Document Intelligence API",
    version="1.0.0",
    description=(
        "Extracts structured prescription fields from supported uploaded images "
        "using image preprocessing, Tesseract OCR, and rule-based extraction."
    ),
    lifespan=lifespan,
)
app.state.prescription_pipeline = PrescriptionPipeline()
app.state.pipeline_admission = None
app.include_router(prescriptions_router, prefix="/api/v1")


async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
) -> PlainTextResponse:
    exception_type = "RuntimeError" if isinstance(exc, RuntimeError) else "UnexpectedException"
    log_application_event(
        event="unexpected_failure",
        stage="api",
        outcome="failed",
        status_code=500,
        exception_type=exception_type,
    )
    return PlainTextResponse("Internal Server Error", status_code=500)


async def request_validation_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    log_application_event(
        event="request_failed",
        stage="request_validation",
        outcome="rejected",
        status_code=422,
        exception_type="RequestValidationError",
    )
    return await request_validation_exception_handler(request, exc)


app.add_exception_handler(Exception, unexpected_exception_handler)
app.add_exception_handler(RequestValidationError, request_validation_handler)
app.middleware_stack = RequestIdMiddleware(app.build_middleware_stack())


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Report application health",
    description="Reports whether the API process is responsive.",
)
def health() -> HealthResponse:
    """Report that the API process is responsive."""
    return HealthResponse(status="ok")


@app.get(
    "/ready",
    response_model=HealthResponse,
    summary="Report whether OCR processing is ready",
    description="Reports whether the configured Tesseract engine is ready.",
    responses={
        503: {
            "model": HealthResponse,
            "description": "Tesseract is unavailable for processing.",
        }
    },
)
def ready(
    pipeline: PrescriptionPipeline = Depends(get_prescription_pipeline),
) -> JSONResponse:
    """Report readiness using the OCR engine configured on the pipeline."""
    try:
        pipeline.ocr_engine.check_readiness()
    except Exception:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready"},
        )

    return JSONResponse(content={"status": "ready"})
