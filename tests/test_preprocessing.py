from src.preprocessing import clean_text, combine_title_description, validate_article


def test_clean_text_html_entities_and_whitespace():
    assert clean_text("  Stocks &quot;rise&quot;  &#36;10\\\\ today ") == \
        'Stocks "rise" $10 today'


def test_clean_text_deterministic_and_empty():
    assert clean_text(None) == ""
    assert clean_text("Hello   World") == clean_text("Hello   World")


def test_combine_title_description():
    assert combine_title_description("Title", "Body text") == "Title Body text"
    assert combine_title_description("", "Body") == "Body"


def test_validate_article():
    assert validate_article("")[0] is False
    assert validate_article("!!! ???")[0] is False
    assert validate_article("one two")[0] is False
    assert validate_article("Markets rose sharply today")[0] is True
