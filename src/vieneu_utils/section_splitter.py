"""Helpers for splitting long book text into sections and chapters."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

BOOK_HEADING_PATTERN = re.compile(
    r"^\s*(?:\[[^\]]+\]\s*)*(book\b[^\n\r]*)$",
    re.IGNORECASE | re.MULTILINE,
)

SECTION_HEADING_KEYWORDS = [
    "chapter",
    "section",
    "letter",
    "part",
    "prologue",
    "epilogue",
    "chương",
    "chuong",
    "phần",
    "phan",
    "hồi",
    "hoi",
    "mục",
    "muc",
]


def _normalize_custom_headings(value: Optional[Any]) -> List[str]:
    if not value:
        return []
    if isinstance(value, list):
        raw_values = value
    else:
        raw_values = str(value).split(",")

    normalized: List[str] = []
    for entry in raw_values:
        if not entry:
            continue
        candidate = str(entry).strip()
        if candidate:
            normalized.append(candidate)
    return normalized


def _keyword_to_regex(keyword: str) -> str:
    escaped = re.escape(keyword.strip())
    if not escaped:
        return ""
    return escaped.replace(r"\ ", r"\s+")


def _clean_heading_text(value: Optional[str]) -> str:
    if not value:
        return ""
    cleaned = re.sub(r"\[[^\]]+\]", "", str(value))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _build_section_heading_pattern(section_headings: Optional[Any] = None) -> re.Pattern[str]:
    keywords: list[str] = []
    if section_headings is not None:
        for heading in _normalize_custom_headings(section_headings):
            lowered = heading.lower()
            if lowered not in keywords:
                keywords.append(lowered)

    if section_headings is None and not keywords:
        keywords = list(SECTION_HEADING_KEYWORDS)

    keyword_regex = "|".join(filter(None, (_keyword_to_regex(word) for word in keywords)))
    if not keyword_regex:
        keyword_regex = "chapter"

    return re.compile(
        rf"^\s*(?:\[[^\]]+\]\s*)*(({keyword_regex})\b[^\n\r]*)$",
        re.IGNORECASE | re.MULTILINE,
    )


def _build_sections_from_matches(
    text: str,
    matches: List[re.Match[str]],
    default_label: str,
    base_offset: int = 0,
) -> List[Dict[str, Any]]:
    sections: List[Dict[str, Any]] = []
    if not matches:
        clean_text = text.strip()
        if clean_text:
            sections.append({"title": "Full Story", "content": clean_text})
        return sections

    first_start = matches[0].start()
    if first_start > 0:
        pre_content = text[:first_start].strip()
        if pre_content:
            sections.append({"title": "Title", "content": pre_content})

    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        if not content:
            continue

        heading_raw = (match.group(0) or "").strip()
        title = _clean_heading_text(match.group(1) or "")
        sections.append(
            {
                "title": title or f"{default_label} {idx + 1}",
                "content": content,
                "heading": heading_raw,
                "heading_start": match.start() + base_offset,
                "heading_end": match.end() + base_offset,
            }
        )

    return sections


def split_text_into_sections(text: str, section_headings: Optional[Any] = None) -> List[Dict[str, str]]:
    """
    Split text into logical sections.

    If book headings exist, split by book first.
    Otherwise split by chapter/section headings.
    """
    book_matches = list(BOOK_HEADING_PATTERN.finditer(text))
    if book_matches:
        return _build_sections_from_matches(text, book_matches, "Book")

    section_pattern = _build_section_heading_pattern(section_headings)
    section_matches = list(section_pattern.finditer(text))
    if section_matches:
        return _build_sections_from_matches(text, section_matches, "Section")

    clean_text = text.strip()
    return [{"title": "Full Story", "content": clean_text}] if clean_text else []


def split_text_into_book_sections(text: str, section_headings: Optional[Any] = None) -> Dict[str, Any]:
    """Return a hierarchy with either books, sections, or full story fallback."""
    book_matches = list(BOOK_HEADING_PATTERN.finditer(text))
    section_pattern = _build_section_heading_pattern(section_headings)

    if book_matches:
        books = _build_sections_from_matches(text, book_matches, "Book")
        for idx, book in enumerate(books, start=1):
            book_content = book.get("content") or ""
            section_matches = list(section_pattern.finditer(book_content))
            if section_matches:
                chapters = _build_sections_from_matches(
                    book_content,
                    section_matches,
                    "Chapter",
                    base_offset=book.get("heading_start") or 0,
                )
            else:
                clean_content = book_content.strip()
                chapters = [{"title": "Full Book", "content": clean_content}] if clean_content else []

            book["chapters"] = chapters
            book["index"] = idx - 1

        return {"kind": "book", "books": books, "sections": []}

    section_matches = list(section_pattern.finditer(text))
    if section_matches:
        sections = _build_sections_from_matches(text, section_matches, "Section")
        return {"kind": "section", "books": [], "sections": sections}

    clean_text = text.strip()
    sections = [{"title": "Full Story", "content": clean_text}] if clean_text else []
    return {"kind": "none", "books": [], "sections": sections}


def flatten_book_hierarchy(hierarchy: Dict[str, Any]) -> List[Dict[str, str]]:
    """Flatten hierarchy output to a chapter list suitable for synthesis loops."""
    kind = hierarchy.get("kind")
    chapters: List[Dict[str, str]] = []

    if kind == "book":
        for book_idx, book in enumerate(hierarchy.get("books") or [], start=1):
            book_title = (book.get("title") or f"Book {book_idx}").strip()
            for chapter_idx, chapter in enumerate(book.get("chapters") or [], start=1):
                chapter_title = (chapter.get("title") or f"Chapter {chapter_idx}").strip()
                full_title = f"{book_title} - {chapter_title}" if chapter_title else book_title
                content = (chapter.get("content") or "").strip()
                if content:
                    chapters.append({"title": full_title, "content": content})
        return chapters

    if kind in {"section", "none"}:
        for idx, section in enumerate(hierarchy.get("sections") or [], start=1):
            title = (section.get("title") or f"Chapter {idx}").strip()
            content = (section.get("content") or "").strip()
            if content:
                chapters.append({"title": title, "content": content})

    return chapters
