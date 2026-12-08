from smsa.data import strip_emoticons
from smsa.normalize import ABLATIONS, FULL, RAW, normalize, repair, segment_hashtag, tokenize


def test_repair_decodes_escapes_and_entities():
    assert repair("can\\u2019t wait\\u002c really &amp; truly") == "can't wait, really & truly"


def test_raw_config_changes_nothing_but_whitespace():
    t = "Sooo GOOD  #NoFilter 😂 can\\u2019t"
    assert normalize(t, RAW) == "Sooo GOOD #NoFilter 😂 can\\u2019t"


def test_full_pipeline():
    out = normalize("Sooooo HAPPY #BestDayEver 😂", FULL)
    assert out == "soo happy best day ever face with tears of joy"


def test_emoji_modes():
    t = "nice 😍"
    assert normalize(t, ABLATIONS["emoji_keep"]) == "nice 😍"
    assert normalize(t, ABLATIONS["emoji_drop"]) == "nice"
    assert "heart" in normalize(t, FULL)


def test_hashtag_modes():
    t = "#lovemylife"
    assert normalize(t, ABLATIONS["hashtag_keep"]) == "#lovemylife"
    assert normalize(t, ABLATIONS["hashtag_strip"]) == "lovemylife"
    assert normalize(t, FULL) == "love my life"


def test_segment_prefers_camel_case():
    assert segment_hashtag("HappyBirthdayRemusLupin") == "Happy Birthday Remus Lupin"
    assert segment_hashtag("iPhone7") == "i Phone 7"


def test_tokenizer_keeps_contractions_and_emoji():
    assert tokenize("can't stop 😂") == ["can't", "stop", "😂"]


def test_strip_emoticons():
    assert strip_emoticons("great day :) see you :-( <3") == "great day see you"
    # not inside words or urls
    assert strip_emoticons("http://x.co/a:b") == "http://x.co/a:b"
