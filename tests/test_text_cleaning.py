from src.text_cleaning import clean, tokens


def test_clean_removes_url_and_placeholder():
    text = "Check https://example.com for {{Order Number}} please!!"
    assert clean(text) == "check for please"


def test_clean_keeps_words_separate():
    assert clean("My name is Anuj") == "my name is anuj"


def test_tokens_removes_stopwords():
    result = tokens("where is my refund money")
    assert "where" not in result
    assert "refund" in result
    assert "money" in result


def test_tokens_stem_mode():
    result = tokens("running studies refunds", mode="stem")
    assert result == ["run", "studi", "refund"]


def test_tokens_lemma_mode_is_default():
    result = tokens("studies refunds")
    assert result == ["study", "refund"]
