"""Normalize explicitly supported prescription field labels in OCR text."""

import re

_FIELD_LABELS = {
    "PATIENT NAME": "PATIENT NAME",
    "PATIENT": "PATIENT NAME",
    "MEDICATION": "MEDICATION",
    "DRUG": "MEDICATION",
    "DOSAGE": "DOSAGE",
    "STRENGTH": "DOSAGE",
}

_LABEL_PATTERN = re.compile(
    r"^[ \t]*(?P<label>PATIENT[ \t]+NAME|PATIENT|MEDICATION|DRUG|DOSAGE|STRENGTH)"
    r"(?=[ \t]*:)",
    flags=re.IGNORECASE,
)
_LINE_ENDING_PATTERN = re.compile(r"(\r\n|\r|\n)")


def normalize_prescription_labels(ocr_text: str) -> str:
    """Canonicalize exact supported labels while preserving all other text."""
    parts = _LINE_ENDING_PATTERN.split(ocr_text)
    for index in range(0, len(parts), 2):
        line = parts[index]
        match = _LABEL_PATTERN.match(line)
        if match is None:
            continue

        label = " ".join(match.group("label").upper().split())
        canonical_label = _FIELD_LABELS[label]
        parts[index] = (
            line[: match.start("label")]
            + canonical_label
            + line[match.end("label") :]
        )

    return "".join(parts)
