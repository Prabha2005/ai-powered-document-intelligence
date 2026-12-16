"""Tests for prescription-extractor evaluation and reporting."""

import csv
import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from google import genai
from google.genai import types

from app.llm.gemini_extractor import (
    GeminiPrescriptionExtractor,
    GeminiResponseValidationError,
)
from app.schemas.prescription import PrescriptionExtraction
from app.services.prescription_extractor import PrescriptionExtractor
from evaluation import compare_prescription_extractors as evaluation


def make_case(
    case_id: str = "case",
    expected: dict[str, str | None] | None = None,
) -> evaluation.EvaluationCase:
    return evaluation.EvaluationCase(
        case_id=case_id,
        ocr_text="PATIENT NAME: SYNTHETIC TEST\nMEDICATION: TEST DRUG\nDOSAGE: 10 MG",
        expected=expected
        or {
            "patient_name": "SYNTHETIC TEST",
            "medication": "TEST DRUG",
            "dosage": "10 MG",
        },
    )


def make_extraction(
    patient_name: str | None = "SYNTHETIC TEST",
    medication: str | None = "TEST DRUG",
    dosage: str | None = "10 MG",
) -> PrescriptionExtraction:
    return PrescriptionExtraction(
        document_type="prescription",
        patient_name=patient_name,
        medication=medication,
        dosage=dosage,
    )


def test_load_dataset_includes_expected_synthetic_edge_cases() -> None:
    cases = evaluation.load_dataset()

    case_ids = {case.case_id for case in cases}
    assert {
        "standard_labels",
        "case_and_spacing_variations",
        "alternative_labels",
        "missing_patient_name",
        "missing_medication",
        "missing_dosage",
        "blank_dosage",
        "unrelated_text",
        "partial_labels",
        "duplicate_patient_conflicting",
        "duplicate_medication_identical",
        "duplicate_dosage_blank",
        "duplicate_patient_blank",
    }.issubset(case_ids)
    assert all(set(case.expected) == set(evaluation.FIELD_NAMES) for case in cases)
    assert all(case.ocr_text.strip() for case in cases)


def test_load_dataset_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    payload = [
        {
            "case_id": "duplicate",
            "ocr_text": "synthetic OCR",
            "expected": {
                "patient_name": None,
                "medication": None,
                "dosage": None,
            },
        }
    ] * 2
    dataset_path = tmp_path / "cases.json"
    dataset_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate evaluation case_id"):
        evaluation.load_dataset(dataset_path)


def test_alternative_label_case_is_correct_for_both_extractors() -> None:
    case = next(
        case
        for case in evaluation.load_dataset()
        if case.case_id == "alternative_labels"
    )
    gemini = Mock(spec=GeminiPrescriptionExtractor)
    gemini.extract.return_value = PrescriptionExtraction(
        document_type="prescription",
        **case.expected,
    )

    rule_record = evaluation.evaluate_extractor(
        [case],
        "rule_based",
        "not_applicable",
        PrescriptionExtractor(),
        "timestamp",
    )[0]
    gemini_record = evaluation.evaluate_extractor(
        [case],
        "gemini",
        "mock-gemini",
        gemini,
        "timestamp",
    )[0]

    assert rule_record.exact_record_correct
    assert gemini_record.exact_record_correct
    gemini.extract.assert_called_once_with(case.ocr_text)


def test_metrics_show_successful_and_end_to_end_denominators() -> None:
    cases = [make_case(f"case-{index}") for index in range(3)]

    extractor = Mock()
    extractor.extract.side_effect = [
        make_extraction(),
        make_extraction(medication="WRONG DRUG"),
        RuntimeError("synthetic failure"),
    ]
    records = evaluation.evaluate_extractor(
        cases,
        "mocked",
        "not_applicable",
        extractor,
        "2026-01-01T00:00:00+00:00",
    )

    metrics = evaluation.calculate_metrics(records)

    assert metrics["total_cases"] == 3
    assert metrics["successful_extractions"] == 2
    assert metrics["failure_count"] == 1
    assert metrics["success_rate"] == pytest.approx(2 / 3)
    assert metrics["fields"]["patient_name"]["successful_only_accuracy"] == 1.0
    assert metrics["fields"]["patient_name"]["end_to_end_accuracy"] == pytest.approx(2 / 3)
    assert metrics["fields"]["medication"]["successful_only_accuracy"] == 0.5
    assert metrics["fields"]["medication"]["end_to_end_correct"] == 1
    assert metrics["fields"]["medication"]["end_to_end_denominator"] == 3
    assert metrics["exact_record_correct"] == 1
    assert metrics["exact_record_denominator"] == 3
    assert metrics["successful_but_incorrect_records"] == 1
    assert records[-1].extraction_succeeded is False
    assert records[-1].failure_type == "RuntimeError"
    assert records[-1].patient_name_correct is False


def test_all_failures_report_zero_metrics_and_no_successful_only_accuracy() -> None:
    cases = [make_case(f"all-fail-{index}") for index in range(3)]
    extractor = Mock()
    extractor.extract.side_effect = [
        RuntimeError("synthetic failure") for _ in cases
    ]
    records = evaluation.evaluate_extractor(
        cases,
        "mocked",
        "not_applicable",
        extractor,
        "2026-01-01T00:00:00+00:00",
    )

    metrics = evaluation.calculate_metrics(records)
    summary = evaluation.render_summary(
        records, "2026-01-01T00:00:00+00:00"
    )

    assert metrics["successful_extractions"] == 0
    assert metrics["failure_count"] == metrics["total_cases"] == len(cases)
    assert metrics["success_rate"] == 0.0
    assert metrics["exact_record_accuracy"] == 0.0
    assert metrics["exact_record_correct"] == 0
    for field in evaluation.FIELD_NAMES:
        field_metrics = metrics["fields"][field]
        assert field_metrics["successful_only_accuracy"] is None
        assert field_metrics["successful_only_denominator"] == 0
        assert field_metrics["end_to_end_accuracy"] == 0.0
        assert field_metrics["end_to_end_correct"] == 0
        assert f"{field}: n/a (0 successful extractions)" in summary


def test_expected_null_fields_score_correct_on_success() -> None:
    case = make_case(
        expected={"patient_name": None, "medication": "TEST DRUG", "dosage": None}
    )
    extractor = Mock()
    extractor.extract.return_value = make_extraction(
        patient_name=None, medication="TEST DRUG", dosage=None
    )

    record = evaluation.evaluate_extractor(
        [case], "mocked", "not_applicable", extractor, "timestamp"
    )[0]

    assert record.extraction_succeeded
    assert record.patient_name_correct
    assert record.dosage_correct
    assert record.exact_record_correct


def test_failures_are_distinguished_from_successful_wrong_values() -> None:
    cases = [make_case("failed"), make_case("wrong")]
    extractor = Mock()
    extractor.extract.side_effect = [
        ValueError("synthetic duplicate label"),
        make_extraction(medication="OTHER SYNTHETIC DRUG"),
    ]

    records = evaluation.evaluate_extractor(
        cases, "mocked", "not_applicable", extractor, "timestamp"
    )

    assert records[0].extraction_succeeded is False
    assert records[0].failure_type == "ValueError"
    assert records[0].failure_category == ""
    assert records[0].http_status is None
    assert records[1].extraction_succeeded is True
    assert records[1].failure_type == ""
    assert records[1].failure_category == ""
    assert records[1].http_status is None
    assert records[1].patient_name_correct
    assert records[1].medication_correct is False


def test_validation_failure_diagnostics_are_empty_and_later_cases_continue(
    tmp_path: Path,
) -> None:
    cases = [make_case("validation-failure"), make_case("following-success")]
    dataset_path = tmp_path / "synthetic-validation-cases.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "case_id": case.case_id,
                    "ocr_text": case.ocr_text,
                    "expected": case.expected,
                }
                for case in cases
            ]
        ),
        encoding="utf-8",
    )
    gemini = Mock(spec=GeminiPrescriptionExtractor)
    gemini.model_name = "mock-gemini"
    gemini.extract.side_effect = [
        GeminiResponseValidationError("synthetic validation failure"),
        make_extraction(),
    ]

    records, _ = evaluation.run_evaluation(
        dataset_path=dataset_path,
        output_directory=tmp_path,
        with_gemini=True,
        gemini_extractor=gemini,
    )

    gemini_records = [record for record in records if record.extractor == "gemini"]
    assert len(gemini_records) == 2
    assert gemini_records[0].extraction_succeeded is False
    assert gemini_records[0].failure_type == "GeminiResponseValidationError"
    assert gemini_records[0].failure_category == ""
    assert gemini_records[0].http_status is None
    assert gemini_records[1].extraction_succeeded is True
    assert gemini_records[1].failure_category == ""
    assert gemini_records[1].http_status is None
    assert gemini.extract.call_count == 2

    csv_path = tmp_path / evaluation.CSV_FILENAME
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    gemini_rows = [row for row in rows if row["extractor"] == "gemini"]
    assert gemini_rows[0]["failure_type"] == "GeminiResponseValidationError"
    assert gemini_rows[0]["failure_category"] == ""
    assert gemini_rows[0]["http_status"] == ""
    assert gemini_rows[1]["failure_category"] == ""
    assert gemini_rows[1]["http_status"] == ""


def test_gemini_is_not_used_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail_if_constructed() -> None:
        raise AssertionError("Gemini must not be constructed by default.")

    monkeypatch.setattr(
        evaluation, "GeminiPrescriptionExtractor", fail_if_constructed
    )

    records, _ = evaluation.run_evaluation(output_directory=tmp_path)

    assert records
    assert {record.extractor for record in records} == {"rule_based"}
    assert {record.model_name for record in records} == {"not_applicable"}


def test_optional_gemini_uses_mock_and_records_its_model(
    tmp_path: Path,
) -> None:
    gemini = Mock(spec=GeminiPrescriptionExtractor)
    gemini.model_name = "mock-gemini"
    gemini.extract.return_value = make_extraction()

    records, _ = evaluation.run_evaluation(
        output_directory=tmp_path,
        with_gemini=True,
        gemini_extractor=gemini,
    )

    gemini_records = [record for record in records if record.extractor == "gemini"]
    assert len(gemini_records) == len(evaluation.load_dataset())
    assert {record.model_name for record in gemini_records} == {"mock-gemini"}
    assert gemini.extract.call_count == len(gemini_records)


def test_gemini_failure_is_not_replaced_by_rule_based_result(
    tmp_path: Path,
) -> None:
    gemini = Mock(spec=GeminiPrescriptionExtractor)
    gemini.model_name = "mock-gemini"
    gemini.extract.side_effect = RuntimeError("synthetic API failure")

    records, _ = evaluation.run_evaluation(
        output_directory=tmp_path,
        with_gemini=True,
        gemini_extractor=gemini,
    )

    rule_records = [record for record in records if record.extractor == "rule_based"]
    gemini_records = [record for record in records if record.extractor == "gemini"]
    assert len(rule_records) == len(evaluation.load_dataset())
    assert len(gemini_records) == len(evaluation.load_dataset())
    assert all(record.extraction_succeeded is False for record in gemini_records)
    assert all(record.failure_type == "RuntimeError" for record in gemini_records)


def test_gemini_diagnostics_are_serialized_and_evaluation_continues(
    tmp_path: Path,
) -> None:
    cases = [make_case("api-failure"), make_case("following-success")]
    dataset_path = tmp_path / "synthetic-cases.json"
    dataset_path.write_text(
        json.dumps(
            [
                {
                    "case_id": case.case_id,
                    "ocr_text": case.ocr_text,
                    "expected": case.expected,
                }
                for case in cases
            ]
        ),
        encoding="utf-8",
    )
    request_count = 0

    def transport_handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        if request_count <= 3:
            return httpx.Response(
                503,
                json={
                    "error": {
                        "code": 503,
                        "message": "synthetic API failure",
                        "status": "UNAVAILABLE",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "document_type": "prescription",
                                            "patient_name": "SYNTHETIC TEST",
                                            "medication": "TEST DRUG",
                                            "dosage": "10 MG",
                                        }
                                    )
                                }
                            ],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "modelVersion": "test-model",
            },
        )

    http_options = types.HttpOptions(
        retry_options=types.HttpRetryOptions(
            attempts=3,
            initial_delay=1.0,
            max_delay=4.0,
            exp_base=2.0,
            jitter=1.0,
            http_status_codes=[408, 500, 502, 503, 504],
        ),
    )
    with httpx.Client(transport=httpx.MockTransport(transport_handler)) as mock_http:
        http_options.httpx_client = mock_http
        client = genai.Client(
            api_key="synthetic-test-api-key",
            http_options=http_options,
        )
        gemini = GeminiPrescriptionExtractor(client=client, model_name="mock-gemini")
        records, _ = evaluation.run_evaluation(
            dataset_path=dataset_path,
            output_directory=tmp_path,
            with_gemini=True,
            gemini_extractor=gemini,
        )

    gemini_records = [record for record in records if record.extractor == "gemini"]
    assert len(gemini_records) == len(cases)
    assert request_count == 4
    assert gemini_records[0].extraction_succeeded is False
    assert gemini_records[0].failure_category == "api_server_error"
    assert gemini_records[0].http_status == 503
    assert gemini_records[1].extraction_succeeded is True
    assert gemini_records[1].failure_category == ""
    assert gemini_records[1].http_status is None

    csv_path = tmp_path / evaluation.CSV_FILENAME
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    gemini_rows = [row for row in rows if row["extractor"] == "gemini"]
    assert gemini_rows[0]["failure_category"] == "api_server_error"
    assert gemini_rows[0]["http_status"] == "503"
    assert gemini_rows[1]["failure_category"] == ""
    assert gemini_rows[1]["http_status"] == ""


def test_reports_include_results_timestamp_and_model_name(
    tmp_path: Path,
) -> None:
    gemini = Mock(spec=GeminiPrescriptionExtractor)
    gemini.model_name = "mock-gemini"
    gemini.extract.return_value = make_extraction()

    records, summary = evaluation.run_evaluation(
        output_directory=tmp_path,
        with_gemini=True,
        gemini_extractor=gemini,
    )
    csv_path = tmp_path / evaluation.CSV_FILENAME
    summary_path = tmp_path / evaluation.SUMMARY_FILENAME

    assert csv_path.is_file()
    assert summary_path.is_file()
    assert summary == summary_path.read_text(encoding="utf-8")
    assert "mock-gemini" in summary
    assert "not_applicable" in summary
    assert "Successful-only field accuracy" in summary
    assert "End-to-end field accuracy" in summary
    assert "Exact-record accuracy" in summary

    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == len(records)
    assert all(row["evaluated_at_utc"].endswith("+00:00") for row in rows)
    assert {row["model_name"] for row in rows if row["extractor"] == "gemini"} == {
        "mock-gemini"
    }
    assert {row["model_name"] for row in rows if row["extractor"] == "rule_based"} == {
        "not_applicable"
    }


def test_report_generation_handles_no_records_with_headers(tmp_path: Path) -> None:
    csv_path = tmp_path / "nested" / "results.csv"

    evaluation.write_csv([], csv_path)

    assert csv_path.is_file()
    assert csv_path.read_text(encoding="utf-8").strip() == ",".join(
        evaluation.EvaluationRecord.__dataclass_fields__
    )
