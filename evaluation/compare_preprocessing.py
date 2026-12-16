"""Compare Tesseract OCR before and after the document preprocessing pipeline.

Text normalization uppercases text and replaces each run of whitespace with a
single space before CER, WER, and exact-match calculations.
"""

import argparse
import csv
import math
import statistics
import sys
from numbers import Real
from pathlib import Path
from typing import Sequence, TypeVar

import cv2
import numpy as np
import pytesseract
from numpy.typing import NDArray

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.preprocessing import ImagePreprocessingError, ImagePreprocessor  # noqa: E402

DEFAULT_ANGLES = (0, 5, -5, 8, -8)
GROUND_TRUTH_LINES = (
    "MEDICAL PRESCRIPTION",
    "PATIENT NAME: JOHN DOE",
    "MEDICATION: PARACETAMOL",
    "DOSAGE: 500 MG",
)
GROUND_TRUTH = "\n".join(GROUND_TRUTH_LINES)
ImageArray = NDArray[np.uint8]
Item = TypeVar("Item")
REPORT_FIELDS = (
    "rotation_angle",
    "pipeline",
    "cer",
    "wer",
    "exact_match",
    "recognized_text",
    "ground_truth",
)


def normalize_text(text: str) -> str:
    """Uppercase text and collapse all whitespace runs to one space."""
    return " ".join(text.upper().split())


def levenshtein_distance(reference: Sequence[Item], hypothesis: Sequence[Item]) -> int:
    """Return the insertion, deletion, and substitution edit distance."""
    if len(reference) > len(hypothesis):
        reference, hypothesis = hypothesis, reference

    previous_row = list(range(len(reference) + 1))
    for hypothesis_index, hypothesis_item in enumerate(hypothesis, start=1):
        current_row = [hypothesis_index]
        for reference_index, reference_item in enumerate(reference, start=1):
            insertion = current_row[reference_index - 1] + 1
            deletion = previous_row[reference_index] + 1
            substitution = previous_row[reference_index - 1] + (
                reference_item != hypothesis_item
            )
            current_row.append(min(insertion, deletion, substitution))
        previous_row = current_row
    return previous_row[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Calculate CER after normalization, safely handling empty references."""
    normalized_reference = normalize_text(reference)
    normalized_hypothesis = normalize_text(hypothesis)
    if not normalized_reference:
        return 0.0 if not normalized_hypothesis else 1.0
    return levenshtein_distance(normalized_reference, normalized_hypothesis) / len(
        normalized_reference
    )


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Calculate WER over normalized word sequences, handling empty references."""
    reference_words = normalize_text(reference).split()
    hypothesis_words = normalize_text(hypothesis).split()
    if not reference_words:
        return 0.0 if not hypothesis_words else 1.0
    return levenshtein_distance(reference_words, hypothesis_words) / len(
        reference_words
    )


def exact_match(reference: str, hypothesis: str) -> bool:
    """Compare normalized strings for exact equality."""
    return normalize_text(reference) == normalize_text(hypothesis)


def validate_angles(angles: Sequence[float]) -> tuple[float, ...]:
    """Validate and normalize the requested rotation angles."""
    if not angles:
        raise ValueError("Provide at least one rotation angle.")
    validated: list[float] = []
    for angle in angles:
        if (
            isinstance(angle, bool)
            or not isinstance(angle, Real)
            or not math.isfinite(angle)
        ):
            raise ValueError(f"Rotation angle must be a finite number: {angle!r}")
        validated.append(float(angle))
    return tuple(validated)


def create_document_image() -> ImageArray:
    """Render the synthetic ground-truth text on a clean white document."""
    image = np.full((900, 1600, 3), 255, dtype=np.uint8)
    baselines = (260, 400, 540, 680)
    for index, (line, baseline) in enumerate(zip(GROUND_TRUTH_LINES, baselines)):
        font_scale = 1.8 if index == 0 else 1.5
        thickness = 4 if index == 0 else 3
        cv2.putText(
            image,
            line,
            (100, baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness,
            lineType=cv2.LINE_AA,
        )
    return image


def rotate_document(image: ImageArray, angle: float) -> ImageArray:
    """Rotate a document around its center, filling uncovered pixels with white."""
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def save_image(image: ImageArray, path: Path) -> None:
    """Save an image or raise an error that identifies the output path."""
    try:
        saved = cv2.imwrite(str(path), image)
    except (cv2.error, OSError) as error:
        raise RuntimeError(f"Unable to save evaluation image '{path}'.") from error
    if not saved:
        raise RuntimeError(f"Unable to save evaluation image '{path}'.")


def run_ocr(image: ImageArray, angle: float, pipeline: str) -> str:
    """Run English Tesseract OCR and add context to OCR failures."""
    try:
        return pytesseract.image_to_string(image, lang="eng")
    except (
        pytesseract.pytesseract.TesseractError,
        pytesseract.pytesseract.TesseractNotFoundError,
        OSError,
    ) as error:
        raise RuntimeError(
            f"Tesseract OCR failed for angle {angle:g} ({pipeline}). "
            "Check that Tesseract and its English language data are installed "
            "and available on PATH."
        ) from error


def make_report_row(
    angle: float, pipeline: str, recognized_text: str
) -> dict[str, float | str | bool]:
    """Build one CSV row from the OCR result and synthetic ground truth."""
    return {
        "rotation_angle": angle,
        "pipeline": pipeline,
        "cer": character_error_rate(GROUND_TRUTH, recognized_text),
        "wer": word_error_rate(GROUND_TRUTH, recognized_text),
        "exact_match": exact_match(GROUND_TRUTH, recognized_text),
        "recognized_text": recognized_text,
        "ground_truth": GROUND_TRUTH,
    }


def run_comparison(
    angles: Sequence[float], project_root: Path = PROJECT_ROOT
) -> list[dict[str, float | str | bool]]:
    """Generate each synthetic rotation and collect both OCR pipeline results."""
    validated_angles = validate_angles(angles)
    image_directory = project_root / "data" / "synthetic" / "preprocessing_evaluation"
    image_directory.mkdir(parents=True, exist_ok=True)
    preprocessor = ImagePreprocessor()
    clean_document = create_document_image()
    rows: list[dict[str, float | str | bool]] = []

    for angle in validated_angles:
        angle_label = f"{angle:g}"
        original_path = image_directory / f"document_angle_{angle_label}_original.png"
        processed_path = (
            image_directory / f"document_angle_{angle_label}_preprocessed.png"
        )
        original_image = rotate_document(clean_document, angle)
        save_image(original_image, original_path)
        try:
            processed_image = preprocessor.preprocess(original_path)
        except (ImagePreprocessingError, cv2.error, OSError) as error:
            raise RuntimeError(
                f"Image preprocessing failed for rotation angle {angle:g}."
            ) from error
        save_image(processed_image, processed_path)

        rows.append(
            make_report_row(
                angle,
                "original",
                run_ocr(original_image, angle, "original"),
            )
        )
        rows.append(
            make_report_row(
                angle,
                "preprocessed",
                run_ocr(processed_image, angle, "preprocessed"),
            )
        )
    return rows


def write_report(
    rows: Sequence[dict[str, float | str | bool]], report_path: Path
) -> None:
    """Write all pipeline results to a UTF-8 CSV report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with report_path.open("w", newline="", encoding="utf-8") as report_file:
            writer = csv.DictWriter(report_file, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as error:
        raise RuntimeError(f"Unable to write CSV report '{report_path}'.") from error


def print_summary(
    rows: Sequence[dict[str, float | str | bool]], image_count: int
) -> None:
    """Print average error rates and exact-match rates for both pipelines."""
    print(f"Number of evaluated images: {image_count}")
    for pipeline in ("original", "preprocessed"):
        pipeline_rows = [row for row in rows if row["pipeline"] == pipeline]
        average_cer = statistics.fmean(float(row["cer"]) for row in pipeline_rows)
        average_wer = statistics.fmean(float(row["wer"]) for row in pipeline_rows)
        exact_match_rate = statistics.fmean(
            bool(row["exact_match"]) for row in pipeline_rows
        )
        print(
            f"{pipeline}: average CER={average_cer:.4f}, "
            f"average WER={average_wer:.4f}, "
            f"exact-match rate={exact_match_rate:.2%}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the configurable synthetic preprocessing comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--angles",
        nargs="+",
        type=float,
        default=list(DEFAULT_ANGLES),
        metavar="DEGREES",
        help="document rotation angles (default: 0 5 -5 8 -8)",
    )
    args = parser.parse_args(argv)
    try:
        angles = validate_angles(args.angles)
        rows = run_comparison(angles)
        report_path = (
            PROJECT_ROOT
            / "reports"
            / "generated"
            / "ocr_preprocessing_comparison.csv"
        )
        write_report(rows, report_path)
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print_summary(rows, len(angles))
    print(f"CSV report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
