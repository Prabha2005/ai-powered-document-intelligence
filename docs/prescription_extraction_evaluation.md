# Prescription Extraction Evaluation

This evaluation uses synthetic OCR text and computer-generated document images only. It does not measure clinical validity or real-world patient-document performance.

## Dataset

The prescription extraction dataset contains 13 synthetic cases: standard labels; case and spacing variations; alternative labels; each field missing; a blank value; unrelated text; partial or extended labels; conflicting duplicate patient labels; identical duplicate medication labels; and blank-plus-populated duplicate dosage and patient labels. Ambiguous duplicate fields have a `null` expected value.

## OCR preprocessing

Tesseract was evaluated on five synthetic documents rotated by 0°, +5°, −5°, +8°, and −8°.

| OCR input | Average CER | Average WER | Exact text matches |
|---|---:|---:|---:|
| Original images | 10.24% | 16.36% | 3/5 (60.0%) |
| Preprocessed images | 0.00% | 0.00% | 5/5 (100.0%) |

These are results for this small generated sample; preprocessing is not guaranteed to improve every OCR result.

## Historical prescription extraction results

Successful-only field accuracy uses successful extractions as its denominator. End-to-end field accuracy counts failed extractions as incorrect and uses all 13 cases. Exact-record accuracy also uses all cases.

| Extractor/run | Model | Evaluation timestamp (UTC) | Extraction success | Successful-only field accuracy (patient / medication / dosage) | End-to-end field accuracy (patient / medication / dosage) | Exact-record accuracy |
|---|---|---|---:|---|---|---:|
| Rule-based (same results in both runs) | N/A | 2026-12-03T13:21:55.529821+00:00 (baseline); 2026-12-03T15:46:56.118315+00:00 (updated) | 9/13; 4 failures | 8/9 (88.9%) each | 8/13 (61.5%) each | 8/13 (61.5%) |
| Gemini, original prompt | `gemini-3.5-flash-lite` | 2026-12-03T13:21:55.529821+00:00 | 11/13; 2 failures | 9/11 (81.8%); 10/11 (90.9%); 10/11 (90.9%) | 9/13 (69.2%); 10/13 (76.9%); 10/13 (76.9%) | 7/13 (53.8%) |
| Gemini, updated prompt | `gemini-3.5-flash-lite` | 2026-12-03T15:46:56.118315+00:00 | 13/13; 0 failures | 12/13 (92.3%) each | 12/13 (92.3%) each | 12/13 (92.3%) |

The updated live run completed extraction for **13/13 cases**; one result was still incorrect. The observed comparison shows higher measured scores in that run, but it does not establish that the prompt change alone caused the difference: the runs occurred at different times and were not repeated as a controlled experiment.

## Latest live comparison — December 3, 2026

The following two consecutive runs used the controlled alternative-label normalizer and `gemini-3.5-flash-lite`. They supplement the historical results above; they do not replace them.

| Run | Evaluation timestamp (UTC) | Gemini results | Rule-based results |
|---|---|---|---|
| 1 | `2026-12-03T18:01:29.277489+00:00` | 13/13 successful; 0 failures; 0 successful-but-incorrect records; 13/13 exact records (100%) | 9/13 successful; 4 intentional duplicate-label rejections; 0 successful-but-incorrect records; 9/13 exact records (69.2%) |
| 2 | `2026-12-03T18:04:31.351535+00:00` | 13/13 successful; 0 failures; 0 successful-but-incorrect records; 13/13 exact records (100%) | 9/13 successful; 4 intentional duplicate-label rejections; 0 successful-but-incorrect records; 9/13 exact records (69.2%) |

In both runs, Gemini achieved **13/13 (100%) successful-only and end-to-end field accuracy** for patient name, medication, and dosage.

The rule-based extractor rejects a case when a field has duplicate labels—including canonical/alias combinations—instead of choosing an ambiguous value. Gemini follows the extraction policy by returning `null` for an ambiguous field while continuing to extract other unambiguous fields. The alternative-label normalizer maps `PATIENT`, `DRUG`, and `STRENGTH` to their canonical labels, resolving the earlier `alternative_labels` mismatch.

These are results from 13 synthetic OCR-text cases across two consecutive runs. They are not a general accuracy guarantee or real clinical validation. The generated CSV and summary currently in `reports/generated/` correspond to Run 2.

## Duplicate labels and historical limitation

In the original Gemini report, duplicate-label cases produced values for ambiguous fields. In the historical updated-prompt report, duplicate fields were returned as `null` while other unambiguous fields were retained. This matches the intended duplicate policy in those evaluated cases.

Alternative labels such as `PATIENT`, `DRUG`, and `STRENGTH` were a limitation in the earlier runs: they were not recognized by the strict exact-label policy, and the historical updated Gemini run returned `null` for that case. The controlled normalizer now maps those exact labels to canonical labels; extended or partial labels remain unsupported.

## Verification and limitations

- Historical verification at the time of the updated-prompt run: Gemini unit tests **21 passed**; full test suite **86 passed**; live Gemini evaluation **13/13 successful extractions**, **12/13 exact records**.
- Current verification following the alternative-label normalizer implementation: full test suite **122 passed**.
- All evaluation documents and inputs are synthetic. The small fixed dataset does not represent handwriting, varied real-world scan quality, or clinical accuracy. Mocked tests verify prompt wiring and response handling; they do not prove that Gemini will consistently follow the instructions.

The detailed extraction reports are retained as generated artifacts: `reports/generated/prescription_extraction_comparison_baseline_20261203.csv`, `reports/generated/prescription_extraction_summary_baseline_20261203.txt`, `reports/generated/prescription_extraction_comparison.csv`, and `reports/generated/prescription_extraction_summary.txt`. The OCR comparison is in `reports/generated/ocr_preprocessing_comparison.csv`.
