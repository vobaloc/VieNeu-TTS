"""Utilities for extracting plain text from document files."""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Callable, Optional, Tuple


def extract_text_from_file(file_path: str | Path, file_content: Optional[bytes] = None) -> Tuple[str, str]:
    """
    Extract plain text content from a document file.

    Returns:
        Tuple of (extracted_text, format_name)
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if file_content is None:
        file_content = path.read_bytes()

    extractors: dict[str, tuple[str, Callable[[bytes], str]]] = {
        ".epub": ("EPUB", _extract_epub),
        ".txt": ("Plain Text", _extract_txt),
        ".md": ("Markdown", _extract_txt),
    }

    if suffix not in extractors:
        supported = ", ".join(sorted(extractors.keys()))
        raise ValueError(f"Unsupported file format: {suffix}. Supported: {supported}")

    format_name, extractor = extractors[suffix]
    text = extractor(file_content)
    return _clean_extracted_text(text), format_name


def extract_epub_text(file_path: str | Path, file_content: Optional[bytes] = None) -> str:
    """Extract plain text from an EPUB file only."""
    text, format_name = extract_text_from_file(file_path, file_content=file_content)
    if format_name != "EPUB":
        raise ValueError(f"Expected EPUB input, but got: {format_name}")
    return text


def _clean_extracted_text(text: str) -> str:
    """Normalize line endings and remove noisy whitespace."""
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{4,}", "\n\n\n", text)

    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def _extract_txt(content: bytes) -> str:
    """Extract text from plain text or markdown files."""
    for encoding in ("utf-8", "utf-16", "latin-1", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def _extract_epub(content: bytes) -> str:
    """Extract text from EPUB by collecting document chapters in reading order."""
    try:
        import ebooklib
        from bs4 import BeautifulSoup
        from ebooklib import epub
    except ImportError as exc:
        raise ImportError(
            "EPUB support requires 'ebooklib' and 'beautifulsoup4'. "
            "Install with: pip install ebooklib beautifulsoup4"
        ) from exc

    book = epub.read_epub(io.BytesIO(content))
    text_parts: list[str] = []

    for item in book.get_items():
        if item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue

        soup = BeautifulSoup(item.get_content(), "html.parser")
        for element in soup(["script", "style", "noscript"]):
            element.decompose()

        text = soup.get_text(separator="\n")
        if text and text.strip():
            text_parts.append(text.strip())

    return "\n\n".join(text_parts)


def get_supported_formats() -> list[dict[str, str]]:
    """Return supported document extensions for extraction."""
    return [
        {"extension": ".epub", "name": "EPUB", "mime": "application/epub+zip"},
        {"extension": ".txt", "name": "Plain Text", "mime": "text/plain"},
        {"extension": ".md", "name": "Markdown", "mime": "text/markdown"},
    ]
