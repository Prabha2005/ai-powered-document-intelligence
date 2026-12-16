"""Tests for the Tesseract OCR engine."""

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import pytesseract
from PIL import Image

from app.ocr import (
    ImageReadError,
    TesseractOCREngine,
    TesseractOCRError,
    UnsupportedImageFormatError,
)
from app.ocr.tesseract_engine import (
    DEFAULT_TESSERACT_TIMEOUT_SECONDS,
    TesseractReadinessError,
)


def create_png(path: Path) -> Path:
    """Create a small valid image for OCR tests."""
    Image.new("RGB", (20, 20), color="white").save(path, format="PNG")
    return path


def test_extract_text_returns_tesseract_result_and_uses_language(
    tmp_path: Path,
) -> None:
    image_path = create_png(tmp_path / "sample.png")
    engine = TesseractOCREngine(language="eng+fra")

    with patch("app.ocr.tesseract_engine.pytesseract.image_to_string") as ocr:
        ocr.return_value = "Prescription text"

        result = engine.extract_text(image_path)

    assert result == "Prescription text"
    ocr.assert_called_once()
    assert ocr.call_args.kwargs["lang"] == "eng+fra"
    assert ocr.call_args.kwargs["timeout"] == DEFAULT_TESSERACT_TIMEOUT_SECONDS


def test_extract_text_raises_for_missing_file(tmp_path: Path) -> None:
    engine = TesseractOCREngine()

    with pytest.raises(FileNotFoundError, match="does not exist"):
        engine.extract_text(tmp_path / "missing.png")


def test_extract_text_rejects_unsupported_extension(tmp_path: Path) -> None:
    unsupported_path = tmp_path / "document.pdf"
    unsupported_path.write_bytes(b"not an image")
    engine = TesseractOCREngine()

    with pytest.raises(UnsupportedImageFormatError, match="Unsupported image extension"):
        engine.extract_text(unsupported_path)


def test_extract_text_raises_for_corrupted_image(tmp_path: Path) -> None:
    corrupted_path = tmp_path / "corrupted.png"
    corrupted_path.write_bytes(b"not a valid PNG")
    engine = TesseractOCREngine()

    with pytest.raises(ImageReadError, match="Unable to read image"):
        engine.extract_text(corrupted_path)


def test_extract_text_wraps_tesseract_errors(tmp_path: Path) -> None:
    image_path = create_png(tmp_path / "sample.png")
    engine = TesseractOCREngine()

    with (
        patch(
            "app.ocr.tesseract_engine.pytesseract.image_to_string",
            side_effect=pytesseract.pytesseract.TesseractError(1, "OCR failed"),
        ),
        pytest.raises(TesseractOCRError, match="Tesseract failed"),
    ):
        engine.extract_text(image_path)


def test_engine_rejects_empty_language() -> None:
    with pytest.raises(ValueError, match="language must not be empty"):
        TesseractOCREngine(language="  ")


def test_readiness_check_uses_configured_executable_and_languages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = r"C:\private\tools\tesseract.exe"
    monkeypatch.setattr(
        pytesseract.pytesseract,
        "tesseract_cmd",
        executable,
    )
    engine = TesseractOCREngine(language="eng+fra")

    with patch(
        "app.ocr.tesseract_engine.subprocess.run",
        return_value=subprocess.CompletedProcess(
            args=[executable, "--list-langs"],
            returncode=0,
            stdout="List of available languages:\neng\nfra\n",
        ),
    ) as probe:
        engine.check_readiness()

    probe.assert_called_once_with(
        [executable, "--list-langs"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=5.0,
        check=False,
    )


def test_readiness_check_rejects_missing_executable_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = r"C:\private\tools\tesseract.exe"
    monkeypatch.setattr(
        pytesseract.pytesseract,
        "tesseract_cmd",
        executable,
    )

    with (
        patch(
            "app.ocr.tesseract_engine.subprocess.run",
            side_effect=FileNotFoundError(f"Unable to run {executable}"),
        ),
        pytest.raises(TesseractReadinessError) as raised,
    ):
        TesseractOCREngine().check_readiness()

    assert str(raised.value) == "Tesseract executable is unavailable."
    assert executable not in str(raised.value)


def test_readiness_check_rejects_missing_configured_language_safely() -> None:
    output = "List of available languages:\neng\n"
    engine = TesseractOCREngine(language="fra")

    with (
        patch(
            "app.ocr.tesseract_engine.subprocess.run",
            return_value=subprocess.CompletedProcess(
                args=["tesseract", "--list-langs"],
                returncode=0,
                stdout=output,
            ),
        ),
        pytest.raises(TesseractReadinessError) as raised,
    ):
        engine.check_readiness()

    assert str(raised.value) == "Required Tesseract language data is unavailable."
    assert output not in str(raised.value)


def test_readiness_check_handles_timeout_without_exposing_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = r"C:\private\tools\tesseract.exe"
    output = "private subprocess output"
    monkeypatch.setattr(
        pytesseract.pytesseract,
        "tesseract_cmd",
        executable,
    )

    with (
        patch(
            "app.ocr.tesseract_engine.subprocess.run",
            side_effect=subprocess.TimeoutExpired(
                cmd=executable,
                timeout=5.0,
                output=output,
            ),
        ),
        pytest.raises(TesseractReadinessError) as raised,
    ):
        TesseractOCREngine().check_readiness()

    assert str(raised.value) == "Tesseract readiness probe timed out."
    assert executable not in str(raised.value)
    assert output not in str(raised.value)


def test_readiness_check_handles_nonzero_exit_without_exposing_output() -> None:
    output = "private Tesseract error output"

    with (
        patch(
            "app.ocr.tesseract_engine.subprocess.run",
            return_value=subprocess.CompletedProcess(
                args=["tesseract", "--list-langs"],
                returncode=1,
                stdout=output,
            ),
        ),
        pytest.raises(TesseractReadinessError) as raised,
    ):
        TesseractOCREngine().check_readiness()

    assert str(raised.value) == "Tesseract readiness probe failed."
    assert output not in str(raised.value)


def test_readiness_check_handles_unexpected_failure_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = r"C:\private\tools\tesseract.exe"
    output = "private subprocess failure"
    monkeypatch.setattr(
        pytesseract.pytesseract,
        "tesseract_cmd",
        executable,
    )

    with (
        patch(
            "app.ocr.tesseract_engine.subprocess.run",
            side_effect=RuntimeError(f"{executable}: {output}"),
        ),
        pytest.raises(TesseractReadinessError) as raised,
    ):
        TesseractOCREngine().check_readiness()

    assert str(raised.value) == "Tesseract readiness probe failed."
    assert executable not in str(raised.value)
    assert output not in str(raised.value)


def test_readiness_timeout_does_not_change_ocr_timeout(
    tmp_path: Path,
) -> None:
    image_path = create_png(tmp_path / "readiness.png")
    engine = TesseractOCREngine()

    with (
        patch(
            "app.ocr.tesseract_engine.subprocess.run",
            return_value=subprocess.CompletedProcess(
                args=["tesseract", "--list-langs"],
                returncode=0,
                stdout="List of available languages:\neng\n",
            ),
        ) as probe,
        patch(
            "app.ocr.tesseract_engine.pytesseract.image_to_string",
            return_value="Prescription text",
        ) as ocr,
    ):
        engine.check_readiness()
        engine.extract_text(image_path)

    assert probe.call_args.kwargs["timeout"] == 5.0
    assert engine.timeout == DEFAULT_TESSERACT_TIMEOUT_SECONDS
    assert ocr.call_args.kwargs["timeout"] == DEFAULT_TESSERACT_TIMEOUT_SECONDS


def test_extract_text_converts_pytesseract_timeout(tmp_path: Path) -> None:
    image_path = create_png(tmp_path / "timeout.png")
    engine = TesseractOCREngine(timeout=0.25)

    with (
        patch(
            "app.ocr.tesseract_engine.pytesseract.image_to_string",
            side_effect=RuntimeError("Tesseract process timeout"),
        ),
        pytest.raises(
            TesseractOCRError,
            match="Tesseract timed out while extracting text",
        ) as raised,
    ):
        engine.extract_text(image_path)

    assert str(raised.value) == "Tesseract timed out while extracting text."
    assert isinstance(raised.value.__cause__, RuntimeError)
    assert str(raised.value.__cause__) == "Tesseract process timeout"


def test_extract_text_reraises_unrelated_runtime_error(tmp_path: Path) -> None:
    image_path = create_png(tmp_path / "runtime-error.png")
    engine = TesseractOCREngine()

    with (
        patch(
            "app.ocr.tesseract_engine.pytesseract.image_to_string",
            side_effect=RuntimeError("unrelated runtime failure"),
        ),
        pytest.raises(RuntimeError, match="unrelated runtime failure"),
    ):
        engine.extract_text(image_path)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), True])
def test_engine_rejects_invalid_timeout(timeout: object) -> None:
    with pytest.raises(
        ValueError,
        match="Tesseract timeout must be a finite positive number",
    ):
        TesseractOCREngine(timeout=timeout)
