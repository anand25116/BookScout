from bookscout.clean import (
    authors_agree,
    clean_description,
    parse_enriched_authors,
    surname,
    text_hash,
)


def test_glued_sentences_are_split():
    assert clean_description("FAME AND FORTUNE.LOSING MEANS") == "FAME AND FORTUNE. LOSING MEANS"
    assert clean_description("live TV.Sixteen-year-old") == "live TV. Sixteen-year-old"
    assert clean_description("men.Oh?Rincewind is") == "men. Oh? Rincewind is"
    assert clean_description('"Great book."The end') == '"Great book." The end'


def test_initials_and_abbreviations_are_left_alone():
    assert clean_description("J.R.R. Tolkien and the U.S.A. today") == \
        "J.R.R. Tolkien and the U.S.A. today"


def test_ellipsis_urls_and_whitespace():
    assert clean_description("BEGUN. . . .In the ruins") == "BEGUN... In the ruins"
    assert clean_description("see http://x.com/a  now\n\nok") == "see now ok"
    assert clean_description("   ") is None
    assert clean_description(None) is None


def test_surname_handles_suffixes_accents_and_non_latin():
    assert surname("Andre Dubus III") == "dubus"
    assert surname("Robert H. Waterman Jr.") == "waterman"
    assert surname("Zoë François") == "francois"
    assert surname("أحمد مراد") == "مراد"


def test_parse_enriched_authors_with_stray_brackets():
    assert parse_enriched_authors("['[Oliver Pötzsch', 'Lee Chadeayne]']") == \
        ["Oliver Pötzsch", "Lee Chadeayne"]
    assert parse_enriched_authors(None) == []


def test_authors_agree_catches_shifted_rows():
    assert authors_agree("Frank Herbert", "['[John Grisham]']") is False
    assert authors_agree("Richard Feynman", "['[Richard P. Feynman', 'Микола Климчук]']") is True
    assert authors_agree("Donna Mabry", "['[Donna Foley Mabry]']") is True
    assert authors_agree(None, "['x']") is False


def test_text_hash_is_stable_and_short():
    assert text_hash("abc") == text_hash("abc") != text_hash("abd")
    assert len(text_hash("abc")) == 16
