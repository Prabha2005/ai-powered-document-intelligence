# AI-Powered Document Intelligence

A Python-based document intelligence prototype for extracting structured information from prescription images using OpenCV, Tesseract OCR, deterministic extraction, and a standalone Gemini LLM extractor.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-green)
![Tests](https://img.shields.io/badge/Tests-234_passed-brightgreen)
![Docker](https://img.shields.io/badge/Docker-Containerized-blue)
![Status](https://img.shields.io/badge/Status-Prototype-orange)

## Features

- Document image preprocessing using OpenCV.
- Grayscale conversion, denoising, deskewing, resizing, and adaptive thresholding.
- Local text recognition using Tesseract OCR.
- Deterministic prescription field extraction and label normalization.
- Standalone Gemini-based structured information extraction.
- Pydantic schema validation and JSON responses.
- FastAPI REST endpoints with interactive API documentation.
- Upload size, image format, and decoded pixel validation.
- Request correlation IDs and structured application logging.
- Configurable concurrency and admission controls.
- Temporary-file cleanup and safe exception handling.
- Docker containerization with non-root execution.
- Comprehensive unit and integration testing.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Backend | FastAPI, Uvicorn |
| Computer Vision | OpenCV, Pillow |
| OCR | Tesseract, pytesseract |
| Generative AI | Google Gemini |
| Data Validation | Pydantic |
| Testing | pytest |
| Containerization | Docker |

## System Architecture

Default API pipeline:

```text
Prescription Image
        |
Upload and Content Validation
        |
OpenCV Image Preprocessing
        |
Tesseract OCR
        |
Label Normalization
        |
Deterministic Field Extraction
        |
Pydantic Schema Validation
        |
Structured JSON Response
```

The standalone Gemini extractor provides an alternative experimental extraction component for OCR text. It is evaluated separately and is not connected to the default HTTP extraction pipeline.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application liveness |
| GET | `/ready` | OCR engine readiness |
| POST | `/api/v1/prescriptions/extract` | Extract prescription fields |
| GET | `/docs` | Swagger API documentation |
| GET | `/redoc` | ReDoc API documentation |

## Example Response

```json
{
  "document_type": "prescription",
  "patient_name": "JOHN DOE",
  "medication": "PARACETAMOL",
  "dosage": "500 MG"
}
```

The example uses fictional information.

## Installation

### Prerequisites

- Python 3.11
- Tesseract OCR with English language data
- Git
- Docker (optional)

Clone the repository:

```bash
git clone https://github.com/Prabha2005/ai-powered-document-intelligence.git
cd ai-powered-document-intelligence
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Open the interactive API documentation: <http://127.0.0.1:8000/docs>

## Docker Setup

```bash
docker build -t document-intelligence .
docker run --rm -p 127.0.0.1:8000:8000 document-intelligence
```

See [the deployment guide](docs/deployment.md) for detailed configuration and deployment instructions.

## Gemini Configuration

The optional standalone Gemini extractor requires a valid Gemini API key.

Use `.env.example` as the configuration reference. Never commit API keys or credentials.

The default API uses deterministic extraction and does not require Gemini.

## Evaluation Results

### OCR Preprocessing

Evaluation on five synthetic rotated document images:

| Metric | Before Preprocessing | After Preprocessing |
|---|---:|---:|
| Character Error Rate | 10.24% | 0% |
| Word Error Rate | 16.36% | 0% |

### Extraction Comparison

| Extraction Method | Exact Synthetic Results |
|---|---:|
| Rule-based extractor | 9/13 |
| Standalone Gemini extractor | 13/13 |

The deterministic extractor intentionally rejects ambiguous duplicate-label cases.

These results are limited to a small synthetic dataset and do not establish real-world or clinical accuracy.

## Automated Testing

Run the test suite:

```bash
python -m pytest
```

Latest recorded results — 16 December 2026:

```text
234 passed, 1 warning in 38.64s
```

Test coverage includes:

- Image preprocessing and OCR
- Extraction and schema validation
- Gemini response handling
- API contracts and error handling
- Concurrency and admission control
- Request IDs and structured logging
- Temporary-file cleanup

## Project Structure

```text
ai-powered-document-intelligence/
├── app/
│   ├── api/
│   ├── core/
│   ├── llm/
│   ├── ocr/
│   ├── preprocessing/
│   ├── schemas/
│   └── services/
├── data/
│   └── synthetic/
├── docs/
├── evaluation/
├── reports/
├── scripts/
├── tests/
│   ├── unit/
│   └── integration/
├── Dockerfile
├── requirements.txt
├── requirements-runtime.txt
├── PROJECT_OVERVIEW.md
└── README.md
```

## Documentation

- [Project Overview](PROJECT_OVERVIEW.md)
- [Deployment Guide](docs/deployment.md)
- [Prescription Extraction Evaluation](docs/prescription_extraction_evaluation.md)
- [Local Concurrency Measurement](docs/local_concurrency_measurement.md)

## Limitations

- Supports prescription images rather than general-purpose documents.
- Supports three extraction fields: patient name, medication, and dosage.
- PDF and multi-page document processing are not implemented.
- Handwriting and real-world clinical accuracy are not validated.
- Gemini is a standalone component, not part of the default API pipeline.
- Authentication, authorization, and deployment-wide monitoring require additional implementation.

## Disclaimer

This project is an educational engineering prototype. It is not a clinically validated system or medical decision-support tool and should not be used to process real patient information without appropriate privacy, security, and regulatory controls.
