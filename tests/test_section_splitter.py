from vieneu_utils.section_splitter import (
    flatten_book_hierarchy,
    split_text_into_book_sections,
    split_text_into_sections,
)


def test_split_text_into_sections_with_chapter_headings():
    text = "CHAPTER 1\nNoi dung 1\n\nCHAPTER 2\nNoi dung 2"
    sections = split_text_into_sections(text)

    assert len(sections) == 2
    assert sections[0]["title"].lower().startswith("chapter")
    assert "Noi dung 1" in sections[0]["content"]
    assert "Noi dung 2" in sections[1]["content"]


def test_split_text_into_book_sections_and_flatten():
    text = (
        "Book One\n"
        "CHAPTER 1\nNoi dung A\n\n"
        "CHAPTER 2\nNoi dung B\n\n"
        "Book Two\n"
        "CHAPTER 1\nNoi dung C"
    )

    hierarchy = split_text_into_book_sections(text)
    flat_chapters = flatten_book_hierarchy(hierarchy)
    chapter_content_entries = [item for item in flat_chapters if "Noi dung" in item["content"]]

    assert hierarchy["kind"] == "book"
    assert len(hierarchy["books"]) == 2
    assert len(chapter_content_entries) == 3
    assert flat_chapters[0]["title"].startswith("Book One")
