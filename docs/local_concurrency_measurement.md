# Local API concurrency measurement

This standalone harness measures bounded HTTP requests against a separately
running local Uvicorn process. It uses one synthetic PNG, the real prescription
extraction endpoint, and the real local Tesseract OCR pipeline. It does not use
real patient data, call Gemini, modify the API, or run as part of pytest.

The harness creates the synthetic image directly with OpenCV and NumPy, using
the existing 1600×900 fixture dimensions and fictitious prescription labels.
It encodes the image once and reuses the same PNG bytes for every request. It
does not import the test module or pytest.

## Prerequisites

- Run commands from the project root in PowerShell.
- Use the project virtual environment and installed dependencies.
- Ensure `tesseract.exe` is available on `PATH` to the Uvicorn process.
- Use a free local port, shown as `8000` below.
- Do not run other API processes against the same dedicated temporary directory.

The route stages uploads in a `TemporaryDirectory` with prefix
`prescription-api-` in [app/api/routes/prescriptions.py](../app/api/routes/prescriptions.py).
The pipeline uses prefix `prescription-ocr-` in
[app/services/prescription_pipeline.py](../app/services/prescription_pipeline.py).
The route also closes each uploaded file in its `finally` block. The harness
checks the dedicated server temp root after warm-up and after each measured
batch. It reports any leftover paths and does not delete them.

## Start the API

In **Terminal A**, create a new temp root and set both variables before Python
starts. The command prints the path; retain it for the harness command in
Terminal B.

```powershell
Set-Location 'D:\prabha\ai-powered-document-intelligence'
$apiTempRoot = Join-Path $env:TEMP ('aipd-api-benchmark-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $apiTempRoot | Out-Null
Write-Host "API_TEMP_ROOT=$apiTempRoot"
$env:TEMP = $apiTempRoot
$env:TMP = $apiTempRoot
```

Check Tesseract availability in the same terminal:

```powershell
Get-Command tesseract -ErrorAction Stop | Format-List Source
tesseract --version
```

Then start exactly one Uvicorn worker, without reload:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Leave Terminal A running. The app’s exported ASGI target is
`app.api.main:app`. The harness only connects to `127.0.0.1`; it has no option
to target a remote host.

## Find and verify the Uvicorn PID

In **Terminal B**, identify the process from its command line and verify its
module target and worker count. This deliberately fails if there is not exactly
one match.

```powershell
Set-Location 'D:\prabha\ai-powered-document-intelligence'
$servers = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and
    $_.CommandLine -match '-m uvicorn app\.api\.main:app' -and
    $_.CommandLine -match '--workers 1'
})
if ($servers.Count -ne 1) {
    throw "Expected exactly one matching Uvicorn process; found $($servers.Count)."
}
$server = $servers[0]
$apiPid = [int]$server.ProcessId
$server | Format-List ProcessId, ParentProcessId, Name, CommandLine
```

Check the liveness endpoint:

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/health'
```

`/health` only verifies that the API responds. The harness makes one real
prescription request as an excluded warm-up; if it does not return HTTP 200,
the measurement is aborted.

## Run the bounded measurement

Paste the exact `API_TEMP_ROOT` path printed in Terminal A. The defaults are
the required levels (1, 2, 4, and 8) and 20 requests per level. The maximum is
bounded at 20 per level; requests are not retried.

```powershell
$apiTempRoot = 'PASTE-THE-API_TEMP_ROOT-PATH-FROM-TERMINAL-A'
$output = '.\reports\api-concurrency-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.json'
.\.venv\Scripts\python.exe -m scripts.measure_api_concurrency `
    --api-pid $apiPid `
    --temp-root $apiTempRoot `
    --port 8000 `
    --levels 1 2 4 8 `
    --requests-per-level 20 `
    --output $output
```

The endpoint and multipart field are `/api/v1/prescriptions/extract` and
`file`, matching the API integration test. Each level is a finite batch. The
script uses `time.perf_counter()` for request and batch elapsed times, with
bounded HTTP phase timeouts and a 50-second overall request deadline.

The JSON report includes request totals, successful/failed counts, status
distribution, transport exception types, min/median/nearest-rank p95/max
latency, batch elapsed time, both throughput measures, 503 count, and temp-root
cleanup status. It also reports a 50 ms sampling interval, monitoring errors,
and sampled peak values for Tesseract descendants and process working sets.
Sampling failures are reported; unavailable metrics are `null`, not zero.

The current API returns the same 503 contract for Tesseract timeouts and other
OCR errors. Therefore, the report explicitly says the confirmed Tesseract
timeout count is **not observable through the current API contract**. It does
not infer timeouts from request latency.

## Stop Uvicorn and inspect temp files

After the harness finishes, return to **Terminal A** and press **Ctrl+C** for
Uvicorn’s normal shutdown. If the server is no longer responding to Ctrl+C,
switch to **Terminal B** and use only the previously verified PID after the
measurement is complete:

```powershell
Stop-Process -Id $apiPid
```

Inspect the dedicated root; do not remove leftovers automatically:

```powershell
Get-ChildItem -LiteralPath $apiTempRoot -Force -Recurse
```

An empty listing indicates no remaining entries. Preserve and inspect any
reported paths before deciding what to do with them.

## Results from the three recorded runs

The averages below are arithmetic means across the three reports:
[run 1](../reports/local_concurrency_measurement.json),
[run 2](../reports/local_concurrency_measurement_run2.json), and
[run 3](../reports/local_concurrency_measurement_run3.json). Throughput is
the mean reported successful requests per second. Latency values are means of
each run's reported median and nearest-rank P95; they are not pooled request
percentiles. Working-set averages are converted from bytes to MiB (dividing by
1,048,576) and rounded to three decimal places.

### Experimental setup

Each run used one Uvicorn worker serving the local FastAPI endpoint
`http://127.0.0.1:8000/api/v1/prescriptions/extract` and the real local
Tesseract OCR pipeline. The same deterministic synthetic PNG was reused for
20 requests at each concurrency level (1, 2, 4, and 8). One successful
warm-up request per run was excluded from the measurements.

### Three-run average by concurrency

| Concurrency | Throughput (successful requests/s) | Median latency (s) | P95 latency (s) | API working-set peak (MiB) | Child-process working-set peak (MiB) | Peak concurrent Tesseract processes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9382 | 10.660 | 20.507 | 158.395 | 49.243 | 1 |
| 2 | 2.2020 | 4.544 | 9.101 | 200.603 | 98.363 | 2 |
| 4 | 3.0387 | 4.048 | 6.596 | 288.416 | 196.201 | 4 |
| 8 | 3.1585 | 4.840 | 6.279 | 453.864 | 361.533 | 8 |

### Per-run outcomes and cleanup

| Run | Measurement result | Successful requests | HTTP 503 responses | Transport exceptions | Warm-up and cleanup results |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | Completed successfully | 80/80 | 0 | 0 | Warm-up and cleanup checks found no application-created temporary directories remaining and no inspection errors. The unrelated `_avast_` entry was reported separately as an unexpected entry and was not deleted. |
| 2 | Completed successfully | 80/80 | 0 | 0 | Warm-up and cleanup checks found no application-created temporary directories remaining and no inspection errors. The unrelated `_avast_` entry was reported separately as an unexpected entry and was not deleted. |
| 3 | Completed successfully | 80/80 | 0 | 0 | Warm-up and cleanup checks found no application-created temporary directories remaining and no inspection errors. The unrelated `_avast_` entry was reported separately as an unexpected entry and was not deleted. |

Each run completed all four measured batches without failed requests, reported
503 responses, transport exceptions, monitoring errors, or application-created
temporary-directory leftovers. The cleanup check did not establish that the
entire temporary root was literally empty because it contained the unrelated
`_avast_` entry.

The confirmed Tesseract timeout count is unavailable through the current API
contract. The API does not expose a distinct timeout result, so the zero
reported 503 counts cannot be used to infer a confirmed timeout count.

### Interpretation and limitations

Throughput improves substantially from concurrency 1 through 4, while the
average throughput increase from concurrency 4 to 8 is only about 3.9%
(3.0387 to 3.1585 successful requests/s). At 8, the average sampled API and
child-process working-set peaks are higher, and the peak concurrent Tesseract
process count doubles from 4 to 8. These runs provide preliminary evidence
favoring concurrency 4 as a resource-conscious operating point for this local
workload. They do not validate concurrency 4 as a production limit.

- This is a measurement on one Windows machine, with one Uvicorn worker and a
  local workload. It does not establish production capacity or multi-worker
  behavior.
- The same deterministic synthetic image was repeated throughout each run;
  results do not represent varied documents or real-world traffic.
- Process and working-set peaks are sampled estimates at 50 ms intervals.
  Short-lived processes or brief peaks can be missed, and separately measured
  peaks must not be interpreted as exact simultaneous memory usage.
- Working set is resident memory reported per process. Summing child
  working sets is not exact physical memory usage and can count shared pages
  more than once.
- Twenty requests per level gives a bounded sample; P95 values are descriptive
  and are not production percentile guarantees.
- The 30-second Tesseract subprocess timeout is not an overall API request
  timeout. The harness's 50-second client deadline is a safety bound, not a
  measurement of Tesseract's timeout.
- AnyIO's default worker-thread limit is not an OCR-specific concurrency
  policy. Measurements at levels up to 8 do not establish that a higher
  concurrency is safe.

