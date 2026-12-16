# Deployment guide

## 1. Scope and current limitations

This guide documents how to configure and run the service; it is not proof that
the application is production-ready. Review and validate the deployment
environment, security controls, capacity, and operational procedures before
exposing the API to users.

The current API pipeline uses the rule-based prescription extractor by default.
Gemini support exists separately, but Gemini is not part of the default
prescription API pipeline. The extraction evaluation uses synthetic OCR text
and computer-generated documents; it does not establish clinical validity or
real-world accuracy. The API does not perform clinical or medication-safety
validation.

There is currently no built-in authentication layer. Do not expose the API
publicly without providing appropriate authentication and access controls at
the deployment layer.

## 2. System requirements

- **Python:** Python 3.11 is recommended by `requirements.txt`. The dependency
  manifest does not declare or enforce a supported Python version range.
- **Tesseract:** Install the Tesseract OCR executable separately and make it
  available to the API process. The default engine requires the `eng` language
  data. The `pytesseract` Python package is a wrapper; installing it alone does
  not install the Tesseract executable or language data.
- **Temporary storage:** The application creates temporary upload and
  preprocessed-image files using the operating system's temporary directory.
  Provide writable temporary storage with enough disk capacity for concurrent
  requests and enough memory for image decoding, preprocessing, and OCR.

## 3. Dependency installation

The project provides one pinned `requirements.txt`; it does not separate
development and production dependencies.

### Windows

From the project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Linux

For example, on a system with Python 3.11 installed:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

## 4. Tesseract installation and verification

Install Tesseract using a trusted distribution for the target operating system.
The executable must be discoverable by the same process environment that
starts Uvicorn. The application does not define a Tesseract-path environment
variable; the OCR engine uses the executable configured by `pytesseract`, which
normally resolves `tesseract` through `PATH`.

### Windows example

Ensure the Tesseract installation directory is on `PATH` for the terminal or
service that will run the API, then verify the executable and English language
data:

```powershell
Get-Command tesseract -ErrorAction Stop
tesseract --version
tesseract --list-langs
```

Confirm that the language listing includes the exact code `eng`.

### Linux example

On Debian/Ubuntu, the following installs the executable and English language
pack:

```sh
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-eng
```

Verify discovery and the installed language:

```sh
command -v tesseract
tesseract --version
tesseract --list-langs
```

Confirm that the language listing includes `eng`. Other distributions may use
different package names.

The API's `GET /ready` endpoint performs its own runtime probe of the configured
Tesseract executable and language data. It returns HTTP 200 when the check
succeeds and HTTP 503 when it fails. The probe has a five-second timeout and is
performed on each readiness request; it is not cached. `GET /health` only
checks that the API responds and does not check Tesseract.

## 5. Environment configuration

The application reads process environment variables directly. It does not
automatically load `.env`; inject settings through the process manager,
container, or orchestrator environment. Do not commit `.env` files or
credentials.

### Admission control

Admission control is process-local and **disabled when
`PRESCRIPTION_PIPELINE_MAX_CONCURRENCY` is unset**. There is no production
default for this setting.

| Variable | Behavior and validation |
|---|---|
| `PRESCRIPTION_PIPELINE_MAX_CONCURRENCY` | Optional active pipeline capacity `A`. When set, it must be a positive integer. If unset, the new admission controls are disabled. |
| `PRESCRIPTION_PIPELINE_MAX_WAITING` | Optional waiting budget `Q`. It must be a nonnegative integer and requires `PRESCRIPTION_PIPELINE_MAX_CONCURRENCY`. If omitted while `A` is set, it defaults to `0`. |
| `PRESCRIPTION_PIPELINE_WAIT_TIMEOUT_SECONDS` | Optional active-slot wait timeout `T`. It must be a finite positive number and requires `PRESCRIPTION_PIPELINE_MAX_CONCURRENCY`. It is required when `Q > 0`; it applies to waiting for an active pipeline slot, not to the total HTTP request. |

With admission enabled, each process allows at most `A + Q` reserved requests
and `A` active pipeline executions. If `A` is unset, setting either of the
other two admission variables is an invalid configuration and startup fails.
Configured values are validated at startup:

- `PRESCRIPTION_PIPELINE_MAX_CONCURRENCY` must be a positive integer.
- `PRESCRIPTION_PIPELINE_MAX_WAITING` may be zero or a positive integer.
- `PRESCRIPTION_PIPELINE_WAIT_TIMEOUT_SECONDS` must be finite and positive
  when configured, and is required when the waiting capacity is greater than
  zero.

Blank or malformed configured values fail startup validation.

Each Uvicorn worker process and each replica has independent in-memory
admission limits. The effective deployment-wide reservation and active
execution bounds therefore multiply by the total number of worker processes
across replicas. Choose these settings together with worker and replica counts;
the project does not prescribe production values.

### Gemini settings

| Variable | Behavior |
|---|---|
| `GEMINI_API_KEY` | Required only when constructing the Gemini extractor without an injected client. A missing or blank value then raises an error. It is not required by the current default rule-based API pipeline. |
| `GEMINI_MODEL` | Optional Gemini extractor model name. It defaults to `gemini-2.5-flash`; a blank configured value is rejected. It does not affect the current default rule-based API pipeline. |

Never put real credentials in documentation, source control, or command
history. Use the deployment platform's secret-injection mechanism if Gemini is
enabled in a future configuration.

## 6. Local Windows startup

From the project root, after installing the dependencies and verifying
Tesseract:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

This binds to loopback and is a local development command, not a production
worker-sizing recommendation. With the server running, use:

- Health: <http://127.0.0.1:8000/health>
- Readiness: <http://127.0.0.1:8000/ready>
- Interactive API documentation: <http://127.0.0.1:8000/docs>
- Alternative API documentation: <http://127.0.0.1:8000/redoc>

## 7. Request limits and production operations

The prescription endpoint accepts BMP, GIF, JPEG, PNG, TIFF, and WEBP images.
The route copies parsed multipart uploads in 64 KiB chunks and enforces a
10 MiB upload limit during that copy, plus a 10,000,000-pixel limit after
decoding the image. These are application-level checks; the upload-size check
happens after FastAPI has parsed the multipart request. They do not replace a
reverse-proxy or ingress request-body limit.

**Deployment recommendations:** set an appropriate proxy/ingress request-body
limit and request timeouts, use HTTPS and an authentication layer, and monitor
temporary-storage disk space and process memory. The application uses the
system temporary directory and does not configure a dedicated volume, quota,
or cleanup job. Normal request cleanup is implemented, but abrupt process or
host termination can leave temporary files behind.

The OCR timeout is 30 seconds for the Tesseract OCR operation; it is not an
overall API request deadline. The readiness probe has a separate five-second
timeout and starts a subprocess each time `/ready` is requested. Set readiness
probe frequency with that cost in mind.

For Linux deployments, a Uvicorn command can use deployment-supplied values:

```sh
python -m uvicorn app.api.main:app --host 0.0.0.0 --port "$PORT" --workers "$WORKERS"
```

This command assumes `PORT` and `WORKERS` are set by the deployment
environment. Select worker counts and admission settings based on measured
capacity for the target workload; the local concurrency measurements are not
production capacity guarantees. Application logs are written to stderr. A
valid incoming `X-Request-ID` is accepted; if the header is absent or invalid,
the middleware generates a UUID. The resulting ID is returned in the response
`X-Request-ID` header and included in application log records. Configure the
hosting platform to collect and retain logs appropriately.

## References

- [`requirements.txt`](../requirements.txt)
- [Local concurrency measurement](./local_concurrency_measurement.md)
- [Prescription extraction evaluation and limitations](./prescription_extraction_evaluation.md)
