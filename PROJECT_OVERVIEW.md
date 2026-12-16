# AI-Powered Document Intelligence — Project Overview

**Assessment date:** 16 December 2026  
**Project status:** implemented prototype / pre-production prescription-extraction API. The automated test suite is currently green, but the service is not yet ready to be exposed as a public or clinical production system.

## Purpose and scope

This project turns a supported prescription **image** into three structured fields:

```json
{
  "document_type": "prescription",
  "patient_name": "JOHN DOE",
  "medication": "PARACETAMOL",
  "dosage": "500 MG"
}
```

Its default implementation is deliberately narrow. It accepts one image, improves it for OCR, uses local Tesseract OCR, and applies deterministic, label-based extraction. It is not a general document-intelligence platform, a PDF processor, a document store, or a clinical decision-support system.

## What is implemented

### Processing flow

`multipart image upload` → `size/content validation` → `temporary staging` → `OpenCV preprocessing` → `Tesseract OCR` → `label normalization` → `rule-based extraction` → `validated JSON response`

1. The API accepts BMP, GIF, JPEG, PNG, TIFF, and WEBP images.
2. It limits uploads to 10 MiB while staging and decoded images to 10,000,000 pixels.
3. Preprocessing converts to grayscale, applies median denoising, deskews detected text, enlarges by 2×, and applies Gaussian adaptive thresholding.
4. Tesseract OCR uses English (`eng`) by default and a 30-second OCR timeout.
5. The extractor reads only complete, colon-delimited lines for `PATIENT NAME`, `MEDICATION`, and `DOSAGE`. It also canonicalizes the exact aliases `PATIENT`, `DRUG`, and `STRENGTH`.
6. Missing or blank values become `null`. Duplicate labels for any one field are rejected as ambiguous by the default API.

No uploaded document or intermediate image is intentionally persisted. Request staging and OCR work use operating-system temporary directories, which are cleaned up in normal execution.

### HTTP API

| Endpoint | Purpose | Current behavior |
|---|---|---|
| `GET /health` | Liveness | Returns `{"status":"ok"}` when the process responds. |
| `GET /ready` | OCR readiness | Verifies Tesseract executable and required language data; returns 200 or 503. |
| `POST /api/v1/prescriptions/extract` | Extraction | Accepts multipart field `file`; returns `PrescriptionExtraction` or a safe error. |
| `GET /docs`, `GET /redoc` | API documentation | FastAPI-generated documentation. |

The extraction endpoint documents and handles 400, 413, 415, 422, 500, and 503 responses. It validates decoded content instead of relying solely on a filename or request content type. PDFs are not supported.

### Reliability and operational controls

- Request IDs: a valid incoming `X-Request-ID` is preserved; otherwise a UUID is generated and returned on every HTTP response.
- Logging: stderr logs include a request ID and fixed event/stage/outcome fields. Application event logging avoids document contents and extracted values.
- Admission control: optional, in-memory, per-process capacity control protects the OCR pipeline. It is **disabled unless** `PRESCRIPTION_PIPELINE_MAX_CONCURRENCY` is set.
- Cleanup: the upload file is closed and temporary directories are released in `finally` blocks, including common failure cases.
- Container: `Dockerfile` uses Python 3.11 slim, installs Tesseract plus English language data, runs as a non-root user, and starts one Uvicorn worker by default.

### Gemini component

`app/llm/gemini_extractor.py` provides a separate Gemini-based structured extractor. It sends OCR text—not source images—to Gemini, asks for JSON that matches the project schema, validates the response, has retry settings, and redacts SDK retry details from logs.

It is **not wired into the default API pipeline**. Enabling or selecting it through the HTTP API has not been implemented. It requires `GEMINI_API_KEY` when constructed without an injected client; `GEMINI_MODEL` defaults to `gemini-2.5-flash`.

## Code and artifact map

| Location | Responsibility |
|---|---|
| `app/api/` | FastAPI application, routes, request IDs, dependencies, admission control. |
| `app/preprocessing/` | OpenCV document-image preparation. |
| `app/ocr/` | Tesseract wrapper, supported-format checks, OCR/readiness timeouts. |
| `app/services/` | Pipeline orchestration, deterministic extraction, label normalization. |
| `app/llm/` | Standalone Gemini OCR-text extractor. |
| `app/schemas/` | Pydantic request/response models. |
| `tests/unit/`, `tests/integration/` | Unit and API/integration coverage. |
| `data/synthetic/` | Synthetic documents and extraction cases only. |
| `evaluation/` | OCR and extractor-comparison scripts. |
| `reports/` | Generated evaluation and local-concurrency results. |
| `docs/deployment.md` | Installation, configuration, and deployment guidance. |
| `docs/prescription_extraction_evaluation.md` | Evaluation method, results, and limitations. |
| `docs/local_concurrency_measurement.md` | Reproducible local benchmark procedure. |

## Verification and evidence

The current local verification run completed on 16 December 2026:

```text
234 passed, 1 warning in 38.64s
```

The warning is a dependency deprecation warning from Starlette TestClient’s use of AnyIO’s `BlockingPortal` alias; it did not fail tests.

The test suite covers preprocessing, Tesseract error/readiness behavior, schema and extractor logic, Gemini response handling, admission control, API contracts, cleanup, cancellation, request-ID behavior, safe event logging, and concurrent HTTP requests.

The project’s recorded evaluation is limited to synthetic data. In the documented five generated rotated-image sample, preprocessing reduced measured average OCR character error rate from 10.24% to 0% and word error rate from 16.36% to 0%. The latest documented controlled Gemini comparison reports 13/13 exact synthetic records, while the rule-based extractor reports 9/13 exact records because duplicate-label cases are intentionally rejected. These figures are useful engineering signals only; they are not real-world, clinical, handwriting, or safety validation.

## Runtime requirements

- Python 3.11 is recommended.
- Tesseract executable plus `eng` language data must be installed and discoverable on `PATH` outside the provided Docker image.
- Install dependencies from `requirements.txt` for development/test work; `requirements-runtime.txt` is the smaller container runtime set.
- Writable temporary disk space and sufficient memory are required for uploaded-image decoding, preprocessing, and OCR.

Important configuration variables:

| Variable | Role |
|---|---|
| `PRESCRIPTION_PIPELINE_MAX_CONCURRENCY` | Enables and sets active pipeline capacity; must be a positive integer. |
| `PRESCRIPTION_PIPELINE_MAX_WAITING` | Optional per-process queue budget; defaults to 0 when concurrency is set. |
| `PRESCRIPTION_PIPELINE_WAIT_TIMEOUT_SECONDS` | Required finite positive active-slot timeout when waiting capacity is above 0. |
| `GEMINI_API_KEY` | Required only for the standalone Gemini extractor. |
| `GEMINI_MODEL` | Optional Gemini model override. |

Each worker and replica has separate in-memory admission limits. Total deployment capacity therefore scales with worker and replica count, and must be sized deliberately.

## Current condition, limitations, and risks

### Ready/healthy aspects

- The core default path is implemented end-to-end, documented, containerized, and presently passes all 234 automated tests.
- Input constraints, OCR failure translation, temporary-file cleanup, request correlation, safe application logs, and optional local admission control have dedicated test coverage.
- The repository includes deployment instructions, synthetic evaluation artifacts, and a local concurrency-measurement harness.

### Not production- or clinically ready

- There is no built-in authentication, authorization, tenant isolation, rate limiting, or audit trail. Do not expose this API publicly without compensating controls at the gateway/deployment layer.
- No HTTPS, secrets-management integration, monitoring backend, alerting, metrics endpoint, tracing, backup/retention policy, or infrastructure-as-code is included.
- The service processes potentially sensitive patient information. It has no explicit privacy/compliance controls, data-processing policy, consent flow, encryption configuration, or regulated-data assessment.
- Normal cleanup is implemented, but an abrupt host/process stop can leave temporary files. No dedicated temp volume, quota, or crash-cleanup job is configured.
- Upload-size enforcement occurs while copying a multipart upload after FastAPI has parsed it. A reverse proxy/ingress body-size limit is still needed.
- OCR timeout is per OCR operation, not an overall request deadline. `/ready` starts a Tesseract subprocess every time and is not cached.
- Admission control is disabled by default, is not shared across workers/replicas, and needs deployment-specific capacity tuning.
- Only English Tesseract is configured. Handwriting, poor scans, uncommon layouts, multi-page documents, PDFs, and other document classes are unsupported or unvalidated.
- Field extraction is intentionally strict and supports only three fields plus three precise aliases. It does not infer values, validate medicine names or doses, detect medical safety issues, or verify patient identity.
- The API rejects duplicate labels entirely, including duplicate labels where one is blank. This is conservative but can reduce usable extraction results.
- Gemini exists as a component but is neither selectable nor used by the public extraction route. Its documented results can therefore not be treated as default API behavior.
- All reported accuracy evidence uses a small synthetic dataset. No representative real-document dataset, human review protocol, error analysis by population/source, clinical validation, or production acceptance threshold is present.
- Dependency versions are pinned, but no vulnerability scan, software bill of materials, license review, CI workflow, release process, or supported-Python enforcement was found in the project files reviewed.
- The project directory is not currently a Git working tree, so no repository history or working-tree cleanliness assessment is available here.

## Recommended next work

1. Define the intended deployment and trust boundary, then add authentication/authorization, HTTPS, ingress limits/timeouts, rate limiting, secrets management, and observability.
2. Establish a governed, de-identified real-world evaluation set with human ground truth. Measure OCR and extraction quality across handwriting, scan quality, layouts, and likely error cases before making accuracy claims.
3. Decide whether the service should remain deterministic or expose Gemini behind an explicit, configurable strategy with cost, latency, fallback, privacy, and failure policies.
4. Add service-level deadlines, deployment-wide queue/capacity controls, metrics, alerts, and resilient temporary-storage management.
5. Add CI, dependency/security scanning, a Python version policy, release/versioning practice, and a source-control repository if this directory is intended to be the project root.
6. Obtain clinical, privacy, security, and compliance review before any use involving real prescriptions or patient data.

## Practical usage

For local setup and running commands, use `docs/deployment.md`. For the precise meaning and limits of reported accuracy, use `docs/prescription_extraction_evaluation.md`. For a reproducible local load check, use `docs/local_concurrency_measurement.md`.

This file is an inventory and current-condition assessment, not a claim of medical, security, privacy, or production certification.
