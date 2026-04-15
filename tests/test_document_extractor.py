from pathlib import Path

import pytest

from vieneu_utils.document_extractor import _clean_extracted_text, extract_epub_text, extract_text_from_file


def test_clean_extracted_text_normalizes_whitespace():
    raw = "  dong 1\r\n\r\n\r\n\r\n dong 2  \n\n\n\n"
    cleaned = _clean_extracted_text(raw)
    assert cleaned == "dong 1\n\n\ndong 2"


def test_extract_text_from_txt_file(tmp_path: Path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Xin chao\nEPUB test", encoding="utf-8")

    text, format_name = extract_text_from_file(file_path)
    assert format_name == "Plain Text"
    assert text == "Xin chao\nEPUB test"


def test_extract_epub_text_rejects_non_epub(tmp_path: Path):
    file_path = tmp_path / "sample.md"
    file_path.write_text("# heading", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected EPUB"):
        extract_epub_text(file_path)
