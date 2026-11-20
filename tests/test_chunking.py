from utils.helpers import chunk_text, clean_text


def test_empty():
    assert chunk_text("") == []
    assert chunk_text("   \n ") == []


def test_chunk_sizes_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(text, size=50, overlap=10)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 50 for c in chunks)
    # consecutive chunks share text
    assert chunks[0].split()[-5:] == chunks[1].split()[:5] or chunks[0][-20:] in chunks[1]


def test_all_words_kept_without_overlap():
    text = " ".join(f"Word{i}." for i in range(1000))
    chunks = chunk_text(text, size=100, overlap=0)
    assert " ".join(chunks).split() == text.split()


def test_long_sentence_hard_split():
    text = "word " * 1000
    chunks = chunk_text(text, size=100, overlap=0)
    assert len(chunks) == 10


def test_clean_text():
    assert clean_text("exam-\nple   text\n\n\n\nnext") == "example text\n\nnext"
