"""Compare rule-based and optional Gemini extraction on synthetic OCR text."""

import argparse
import csv
import json
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, Sequence

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.llm.gemini_extractor import (  # noqa: E402
    GeminiAPIError,
    GeminiPrescriptionExtractor,
)
from app.schemas.prescription import PrescriptionExtraction  # noqa: E402
from app.services.prescription_extractor import PrescriptionExtractor  # noqa: E402

logger = logging.getLogger(__name__)

FIELD_NAMES = ("patient_name", "medication", "dosage")
DATASET_PATH = PROJECT_ROOT / "data" / "synthetic" / "prescription_extraction_cases.json"
OUTPUT_DIRECTORY = PROJECT_ROOT / "reports" / "generated"
CSV_FILENAME = "prescription_extraction_comparison.csv"
SUMMARY_FILENAME = "prescription_extraction_summary.txt"


@dataclass(frozen=True)
class EvaluationCase:
    """One synthetic OCR input and its expected prescription fields."""

    case_id: str
    ocr_text: str
    expected: dict[str, str | None]


@dataclass(frozen=True)
class EvaluationRecord:
    """One case result for one extractor, including field-level correctness."""

    case_id: str
    ocr_text: str
    extractor: str
    model_name: str
    evaluated_at_utc: str
    extraction_succeeded: bool
    failure_type: str
    failure_category: str
    http_status: int | None
    expected_patient_name: str
    predicted_patient_name: str
    patient_name_correct: bool
    expected_medication: str
    predicted_medication: str
    medication_correct: bool
    expected_dosage: str
    predicted_dosage: str
    dosage_correct: bool
    exact_record_correct: bool


class PrescriptionTextExtractor(Protocol):
    """The text-extraction interface shared by the evaluated extractors."""

    def extract(self, ocr_text: str) -> PrescriptionExtraction:
        """Extract prescription fields from OCR text."""


def load_dataset(dataset_path: Path = DATASET_PATH) -> list[EvaluationCase]:
    """Load and validate the synthetic extraction evaluation dataset."""
    try:
        raw_cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"Unable to read evaluation dataset: {dataset_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Evaluation dataset is invalid JSON: {dataset_path}") from error

    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")

    cases: list[EvaluationCase] = []
    seen_case_ids: set[str] = set()
    for index, raw_case in enumerate(raw_cases):
        if not isinstance(raw_case, dict):
            raise ValueError(f"Dataset entry {index} must be a JSON object.")

        case_id = raw_case.get("case_id")
        ocr_text = raw_case.get("ocr_text")
        expected = raw_case.get("expected")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Dataset entry {index} has an invalid case_id.")
        if case_id in seen_case_ids:
            raise ValueError(f"Duplicate evaluation case_id: {case_id}")
        if not isinstance(ocr_text, str) or not ocr_text.strip():
            raise ValueError(f"Dataset case '{case_id}' has invalid OCR text.")
        if not isinstance(expected, dict) or set(expected) != set(FIELD_NAMES):
            raise ValueError(
                f"Dataset case '{case_id}' must define exactly {FIELD_NAMES}."
            )
        if any(value is not None and not isinstance(value, str) for value in expected.values()):
            raise ValueError(f"Dataset case '{case_id}' has invalid expected fields.")

        seen_case_ids.add(case_id)
        cases.append(EvaluationCase(case_id, ocr_text, expected))
    return cases


def _normalize_field(value: str | None) -> str | None:
    """Normalize strings for case-insensitive, whitespace-insensitive scoring."""
    if value is None:
        return None
    return " ".join(value.casefold().split())


def _field_matches(expected: str | None, predicted: str | None) -> bool:
    return _normalize_field(expected) == _normalize_field(predicted)


def evaluate_extractor(
    cases: Sequence[EvaluationCase],
    extractor_name: str,
    model_name: str,
    extractor: PrescriptionTextExtractor,
    evaluated_at_utc: str,
) -> list[EvaluationRecord]:
    """Evaluate one extractor while recording failures separately from mismatches."""
    records: list[EvaluationRecord] = []
    for case in cases:
        failure_category = ""
        http_status = None
        try:
            extraction = extractor.extract(case.ocr_text)
            if not isinstance(extraction, PrescriptionExtraction):
                raise TypeError("Extractor did not return PrescriptionExtraction.")
        except (RuntimeError, ValueError, TypeError) as error:
            if isinstance(error, GeminiAPIError):
                failure_category = error.failure_category
                http_status = error.http_status
            logger.warning(
                "Extraction failed for case %s using %s "
                "(%s; category=%s; http_status=%s).",
                case.case_id,
                extractor_name,
                type(error).__name__,
                failure_category,
                http_status,
            )
            predicted: dict[str, str | None] = {field: None for field in FIELD_NAMES}
            successful = False
            failure_type = type(error).__name__
        else:
            predicted = {field: getattr(extraction, field) for field in FIELD_NAMES}
            successful = True
            failure_type = ""

        correct = {
            field: successful and _field_matches(case.expected[field], predicted[field])
            for field in FIELD_NAMES
        }
        records.append(
            EvaluationRecord(
                case_id=case.case_id,
                ocr_text=case.ocr_text,
                extractor=extractor_name,
                model_name=model_name,
                evaluated_at_utc=evaluated_at_utc,
                extraction_succeeded=successful,
                failure_type=failure_type,
                failure_category=failure_category,
                http_status=http_status,
                expected_patient_name=case.expected["patient_name"] or "",
                predicted_patient_name=predicted["patient_name"] or "",
                patient_name_correct=correct["patient_name"],
                expected_medication=case.expected["medication"] or "",
                predicted_medication=predicted["medication"] or "",
                medication_correct=correct["medication"],
                expected_dosage=case.expected["dosage"] or "",
                predicted_dosage=predicted["dosage"] or "",
                dosage_correct=correct["dosage"],
                exact_record_correct=successful and all(correct.values()),
            )
        )
    return records


def calculate_metrics(records: Sequence[EvaluationRecord]) -> dict[str, object]:
    """Calculate successful-only and end-to-end metrics with explicit denominators."""
    if not records:
        raise ValueError("Cannot calculate metrics without evaluation records.")

    total_cases = len(records)
    successful = [record for record in records if record.extraction_succeeded]
    success_count = len(successful)
    field_metrics: dict[str, dict[str, int | float | None]] = {}
    for field in FIELD_NAMES:
        correct_count = sum(
            bool(getattr(record, f"{field}_correct")) for record in successful
        )
        end_to_end_correct_count = sum(
            bool(getattr(record, f"{field}_correct")) for record in records
        )
        field_metrics[field] = {
            "successful_only_correct": correct_count,
            "successful_only_denominator": success_count,
            "successful_only_accuracy": (
                correct_count / success_count if success_count else None
            ),
            "end_to_end_correct": end_to_end_correct_count,
            "end_to_end_denominator": total_cases,
            "end_to_end_accuracy": end_to_end_correct_count / total_cases,
        }

    return {
        "total_cases": total_cases,
        "successful_extractions": success_count,
        "failure_count": total_cases - success_count,
        "success_rate": success_count / total_cases,
        "successful_but_incorrect_records": sum(
            not record.exact_record_correct for record in successful
        ),
        "exact_record_correct": sum(record.exact_record_correct for record in records),
        "exact_record_denominator": total_cases,
        "exact_record_accuracy": (
            sum(record.exact_record_correct for record in records) / total_cases
        ),
        "fields": field_metrics,
    }


def write_csv(records: Sequence[EvaluationRecord], output_path: Path) -> None:
    """Write case-level results to CSV, creating the parent directory if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(asdict(records[0]).keys()) if records else list(
        EvaluationRecord.__dataclass_fields__
    )
    try:
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(asdict(record) for record in records)
    except OSError as error:
        raise RuntimeError(f"Unable to write evaluation CSV: {output_path}") from error


def render_summary(
    records: Sequence[EvaluationRecord], evaluated_at_utc: str
) -> str:
    """Render a concise, denominator-explicit report for each evaluated extractor."""
    if not records:
        raise ValueError("Cannot summarize an empty evaluation.")

    lines = [
        "Prescription extraction evaluation (synthetic OCR text only)",
        f"Evaluated at (UTC): {evaluated_at_utc}",
        "",
    ]
    extractor_names = list(dict.fromkeys(record.extractor for record in records))
    for extractor_name in extractor_names:
        extractor_records = [
            record for record in records if record.extractor == extractor_name
        ]
        metrics = calculate_metrics(extractor_records)
        model_names = list(dict.fromkeys(record.model_name for record in extractor_records))
        lines.extend(
            [
                f"{extractor_name} (model: {', '.join(model_names)}):",
                (
                    f"  Extraction success: {metrics['successful_extractions']}/"
                    f"{metrics['total_cases']} ({metrics['success_rate']:.1%}); "
                    f"failures: {metrics['failure_count']}; "
                    "successful but incorrect records: "
                    f"{metrics['successful_but_incorrect_records']}."
                ),
                "  Successful-only field accuracy:",
            ]
        )
        for field in FIELD_NAMES:
            field_metric = metrics["fields"][field]
            successful_accuracy = field_metric["successful_only_accuracy"]
            if successful_accuracy is None:
                successful_score = "n/a (0 successful extractions)"
            else:
                successful_score = (
                    f"{field_metric['successful_only_correct']}/"
                    f"{field_metric['successful_only_denominator']} "
                    f"({successful_accuracy:.1%})"
                )
            lines.append(f"    {field}: {successful_score}")
        lines.append("  End-to-end field accuracy (failures count incorrect):")
        for field in FIELD_NAMES:
            field_metric = metrics["fields"][field]
            lines.append(
                f"    {field}: {field_metric['end_to_end_correct']}/"
                f"{field_metric['end_to_end_denominator']} "
                f"({field_metric['end_to_end_accuracy']:.1%})"
            )
        lines.append(
            "  Exact-record accuracy: "
            f"{metrics['exact_record_correct']}/{metrics['exact_record_denominator']} "
            f"({metrics['exact_record_accuracy']:.1%})."
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_summary(summary: str, output_path: Path) -> None:
    """Write the text summary, creating its parent directory if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        output_path.write_text(summary, encoding="utf-8")
    except OSError as error:
        raise RuntimeError(f"Unable to write evaluation summary: {output_path}") from error


def run_evaluation(
    dataset_path: Path = DATASET_PATH,
    output_directory: Path = OUTPUT_DIRECTORY,
    with_gemini: bool = False,
    gemini_extractor: PrescriptionTextExtractor | None = None,
) -> tuple[list[EvaluationRecord], str]:
    """Run rule-based evaluation and optionally call the real Gemini extractor.

    Supplying ``gemini_extractor`` supports isolated tests. In normal use,
    ``with_gemini=True`` constructs the real extractor and requires its API key.
    """
    cases = load_dataset(dataset_path)
    evaluated_at_utc = datetime.now(timezone.utc).isoformat()
    records = evaluate_extractor(
        cases,
        extractor_name="rule_based",
        model_name="not_applicable",
        extractor=PrescriptionExtractor(),
        evaluated_at_utc=evaluated_at_utc,
    )

    if with_gemini:
        if gemini_extractor is None:
            load_dotenv(PROJECT_ROOT / ".env", override=False)
            selected_gemini = GeminiPrescriptionExtractor()
        else:
            selected_gemini = gemini_extractor
        model_name = getattr(selected_gemini, "model_name", "unknown")
        records.extend(
            evaluate_extractor(
                cases,
                extractor_name="gemini",
                model_name=model_name,
                extractor=selected_gemini,
                evaluated_at_utc=evaluated_at_utc,
            )
        )

    csv_path = output_directory / CSV_FILENAME
    summary_path = output_directory / SUMMARY_FILENAME
    write_csv(records, csv_path)
    summary = render_summary(records, evaluated_at_utc)
    write_summary(summary, summary_path)
    return records, summary


def main(argv: Sequence[str] | None = None) -> int:
    """Run the rule-based evaluation and optionally enable live Gemini calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-gemini",
        action="store_true",
        help="also call Gemini (requires GEMINI_API_KEY)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="path to synthetic evaluation JSON",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIRECTORY,
        help="directory for generated CSV and summary reports",
    )
    args = parser.parse_args(argv)
    try:
        records, summary = run_evaluation(
            dataset_path=args.dataset,
            output_directory=args.output_dir,
            with_gemini=args.with_gemini,
        )
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")

    print(summary, end="")
    print(f"Detailed CSV: {args.output_dir / CSV_FILENAME}")
    print(f"Summary: {args.output_dir / SUMMARY_FILENAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
