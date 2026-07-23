import pytest
from src.preprocess import clean_text

def test_clean_text():
    # Test lowercase and punctuation removal
    text1 = "Hello! THIS is a TEST..."
    cleaned1 = clean_text(text1)
    # After cleaning, stopwords 'this', 'is', 'a' are removed
    # 'hello', 'test' are stemmed
    assert "hello" in cleaned1
    assert "test" in cleaned1
    assert "!" not in cleaned1

def test_clean_text_stopwords():
    text2 = "The quick brown fox jumps over the lazy dog"
    cleaned2 = clean_text(text2)
    # 'the' is a stopword
    assert "the" not in cleaned2
    assert "quick" in cleaned2
