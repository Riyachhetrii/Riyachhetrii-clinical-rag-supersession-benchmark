from src.chunking import chunk_text, checksum, normalize_whitespace, build_chunks


def test_normalize_whitespace_collapses_spaces():
    assert normalize_whitespace("a   b\n\tc") == "a b c"


def test_chunk_text_respects_word_limit():
    text = " ".join(f"word{i}" for i in range(500)) + "."
    chunks = chunk_text(text, max_words=200)
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c.split()) <= 220  # small slack for sentence-boundary rounding


def test_chunk_text_empty_input():
    assert chunk_text("") == []


def test_checksum_deterministic():
    assert checksum("hello") == checksum("hello")
    assert checksum("hello") != checksum("world")


def test_build_chunks_tags_metadata():
    chunks = build_chunks("Some recommendation text.", "USPSTF", 2022, "newer",
                           "topic-x", "http://example.org", source_status="PLACEHOLDER")
    assert len(chunks) == 1
    c = chunks[0]
    assert c.issuing_body == "USPSTF"
    assert c.publication_year == 2022
    assert c.version == "newer"
    assert c.source_status == "PLACEHOLDER"
