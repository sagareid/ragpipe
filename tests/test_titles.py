import pytest

from ragpipe.indexing.titles import clean_title

HELPJUICE = ("helpjuice_production%2Fuploads%2Fupload%2Fimage%2F2329%2Fdirect%2F"
             "1526996160411-FullStory+Mutual+Non-Disclosure+Agreement+2018")


@pytest.mark.parametrize("title,clean", [
    ("DBT%20Mutual%20NDA", "DBT Mutual NDA"),
    ("12032018_NDA_The%20Munt_EN", "12032018 NDA The Munt EN"),
    (HELPJUICE, "1526996160411 FullStory Mutual Non Disclosure Agreement 2018"),
    ("scan_0042", "scan 0042"),
    ("TCP/IP", "TCP/IP"),
    ("100% organic", "100% organic"),
    ("C++ for beginners", "C++ for beginners"),
    ("  Terms \n of\t  Use ", "Terms of Use"),
    ("https://example.com/docs/privacy-policy", "privacy policy"),
    ("https://example.com/docs/privacy-policy/", "privacy policy"),
    ("HTTP://example.com/", "example.com"),
    ("a%2fb", "b"),
])
def test_cleaned(title, clean):
    assert clean_title(title) == clean


@pytest.mark.parametrize("title", ["", "   ", "___", "-- + --", "%20%20", "()[]!"])
def test_nothing_readable(title):
    assert clean_title(title) == ""


def test_long_title_is_cut_at_a_word_end():
    words = " ".join(["word"] * 60)  # 299 characters; character 200 is inside a word
    assert clean_title(words) == " ".join(["word"] * 40)


def test_title_of_exactly_200_characters_is_whole():
    title = "a" * 99 + " " + "b" * 100
    assert clean_title(title) == title
    assert clean_title(title + " more") == title


def test_long_single_word_is_cut_at_200():
    assert clean_title("x" * 250) == "x" * 200
