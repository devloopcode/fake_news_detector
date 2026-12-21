"""Tests for fake_news.preprocess."""

import pandas as pd
import pytest

from fake_news import preprocess as pp
from fake_news.preprocess import PreprocessOptions


# ------------------------------------------------------------ de-leaking


def test_strip_html() -> None:
    assert pp.strip_html("<b>Hi</b> &amp; bye").split() == ["Hi", "&", "bye"]


def test_normalize_quotes_unifies_apostrophe_styles() -> None:
    a = pp.normalize_quotes("Trump\u2019s plan, don't")
    b = pp.normalize_quotes("Trump's plan, don t")
    assert a == b == "Trump s plan, don t"
    assert pp.normalize_quotes("\u201cquoted\u201d") == '"quoted"'


def test_remove_reuters_tags() -> None:
    assert pp.remove_reuters_tags("WASHINGTON (Reuters) - The Senate voted.") == "The Senate voted."
    assert pp.remove_reuters_tags("JACKSON, Ga. (Reuters) - Down a road") == "Down a road"
    assert pp.remove_reuters_tags("said (Reuters) - more") == "said more"
    # A plain mention of Reuters as a news source is content and stays
    assert "Reuters/Ipsos" in pp.remove_reuters_tags("a Reuters/Ipsos poll")


@pytest.mark.parametrize(
    "text",
    [
        "End of story. Featured image via Drew Angerer/Getty Images",
        "End of story. Photo by Scott Olson/Getty Images.",
        "End of story. Featured image via screen capture",
        "End of story. image via screen capture",
        "End of story. Chip Somodevilla/Getty Images",
    ],
)
def test_remove_photo_credits(text: str) -> None:
    out = pp.tidy_whitespace(pp.remove_photo_credits(text))
    assert out == "End of story."


def test_photo_credit_does_not_eat_lowercase_content() -> None:
    out = pp.remove_photo_credits("the senator said on monday Win McNamee/Getty Images")
    assert out.startswith("the senator said on monday")


def test_remove_urls_emails_handles() -> None:
    text = "See https://t.co/abc and www.site.com, pic.twitter.com/xyz, twitchy.com. Mail bkew@breitbart. com or @user"
    out = pp.tidy_whitespace(pp.remove_urls_emails_handles(text))
    for gone in ["http", "www", "pic.twitter", "twitchy", "breitbart", "@user", "bkew"]:
        assert gone not in out
    assert out.startswith("See")


def test_remove_signoffs() -> None:
    t = "Story text. Follow Pam Key on Twitter @pamkeyNEN"
    assert pp.tidy_whitespace(pp.remove_signoffs(t)) == "Story text."
    t2 = "Story. SUPPORT 21WIRE SUBSCRIBE & BECOME A MEMBER @21WIRE.TV"
    assert "21WIRE" not in pp.remove_signoffs(t2).upper()
    # ordinary use of the phrase must survive
    assert "become a member of NATO" in pp.remove_signoffs("Montenegro will become a member of NATO.")


def test_remove_leakage_full_and_non_string() -> None:
    raw = "LONDON (Reuters) - Shares rose \u201csharply\u201d. Featured image via Getty Images"
    assert pp.remove_leakage(raw) == 'Shares rose "sharply".'
    assert pp.remove_leakage(None) == ""
    assert pp.remove_leakage(float("nan")) == ""


def test_clean_title() -> None:
    assert pp.clean_title("Talks Collapse - The New York Times") == "Talks Collapse"
    assert pp.clean_title("Police Act - Breitbart") == "Police Act"
    assert pp.clean_title("SHE DID WHAT? [VIDEO]") == "SHE DID WHAT?"
    assert pp.clean_title("Mystery solved | twitchy.com") == "Mystery solved"
    assert pp.clean_title(None) == ""


# ------------------------------------------------------------ normalization


def test_tokenize() -> None:
    assert pp.tokenize("Wow!! It s 2016, café") == ["Wow", "!", "!", "It", "s", "2016", "café"]


def test_normalize_defaults() -> None:
    out = pp.normalize("Hello, World!! Is it 2016?")
    assert out == "hello world ! ! is it 2016 ?"


def test_normalize_flags() -> None:
    text = "The 3 Articles were Running"
    assert pp.normalize(text, PreprocessOptions(numbers="token")) == "the 0 articles were running"
    assert pp.normalize(text, PreprocessOptions(numbers="remove")) == "the articles were running"
    assert pp.normalize(text, PreprocessOptions(remove_stopwords=True)) == "3 articles running"
    assert pp.normalize("Hi!", PreprocessOptions(punctuation="remove")) == "hi"
    assert pp.normalize("Hi!", PreprocessOptions(lowercase=False, punctuation="keep")) == "Hi!"


def test_lemmatize_flag() -> None:
    out = pp.normalize("articles was running has geese", PreprocessOptions(lemmatize=True))
    assert out == "article was run has goose"  # 'was'/'has' not mangled into 'wa'/'ha'


def test_options_from_dict_ignores_unknown() -> None:
    o = PreprocessOptions.from_dict({"lowercase": False, "unknown": 1})
    assert o.lowercase is False and o.numbers == "keep"


# ------------------------------------------------------------ frame + vocabulary


def test_preprocess_frame_columns() -> None:
    df = pd.DataFrame(
        {"title": ["Big News - Breitbart", None], "text": ["BERLIN (Reuters) - It's out!", ""]}
    )
    out = pp.preprocess_frame(df)
    assert out.loc[0, "title_clean"] == "big news"
    assert out.loc[0, "text_clean"] == "it s out !"
    assert out.loc[0, "content_clean"] == "big news it s out !"
    assert out.loc[1, "content_clean"] == ""
    assert "title_clean" not in df.columns


def test_vocabulary() -> None:
    s = pd.Series(["The cat", "the dog", None])
    assert pp.vocabulary(s) == {"The", "cat", "the", "dog"}
    assert pp.vocabulary(s, lowercase=True) == {"the", "cat", "dog"}


# ------------------------------------------------------------ step-3 re-audit fixes


def test_signoff_does_not_cut_email_in_half() -> None:
    raw = ("He writes for Breitbart News. You can follow him on Twitter @tciccotta "
           "or email him at tciccotta@breitbart. com")
    out = pp.remove_leakage(raw)
    assert "bart" not in out.lower().replace("breitbart news", "")
    assert out.startswith("He writes for Breitbart News.")


@pytest.mark.parametrize(
    "boilerplate",
    [
        "This article was funded in part by SAP. It was independently created by the Reuters "
        "editorial staff. SAP had no editorial involvement in its creation or production.",
        "(Reporting by Doina Chiacu; Editing by Jonathan Oatis)",
        "(Want to get this briefing by email? Here s the .)",
        "What did you like? What do you want to see here? Let us know at .",
        "Reach him directly at .",
        "His new book, How Trump Won: The Inside Story of a Revolution, is available from Regnery.",
        "He is a founding member of the Breitbart Texas team.",
        "The Associated Press contributed to this report.",
        "The post Iraqi Army Finds Missiles appeared first on We Are Change .",
        "Tune in to the Alternate Current Radio Network (ACR)",
        "Please LIKE and SHARE this story on Facebook or Twitter.",
        "Read more: Daily Mail",
        "READ MORE DALLAS SHOOTING NEWS AT: Dallas Shooting Files",
        "Support our work by subscribing and becoming a member at .TV",
        "Featured images via Twitter.",
    ],
)
def test_reaudit_boilerplate_removed(boilerplate: str) -> None:
    assert pp.remove_leakage("The vote passed. " + boilerplate) == "The vote passed."


def test_featured_images_in_a_sentence_is_kept() -> None:
    text = "Sabo has previously featured images of Trump in his street art."
    assert pp.remove_leakage(text) == text


def test_clean_title_onion_double_suffix() -> None:
    assert pp.clean_title("Area Man Wins - The Onion - America's Finest News Source") == "Area Man Wins"
    assert pp.clean_title("How Schools Can Improve Math - The Onion") == "How Schools Can Improve Math"


def test_follow_signoff_takes_whole_sentence() -> None:
    raw = ("He reports for Breitbart Tech. You can follow him on Twitter @MrNashington "
           "or like his page at Facebook.  ")
    assert pp.remove_leakage(raw) == "He reports for Breitbart Tech."


def test_21wire_says_opening_removed() -> None:
    assert pp.remove_leakage("21st Century Wire says Amid the noise") == "Amid the noise"


def test_spaced_domains_removed() -> None:
    raw = "Talks went on pic. twitter. com/abc12 and more at nytimes. com. Or breitbart. com/news"
    out = pp.tidy_whitespace(pp.remove_urls_emails_handles(raw))
    for gone in ["pic", "twitter", "nytimes", "breitbart", "com"]:
        assert gone not in out
    # a new sentence starting with a capital is not a domain
    keep = "He loves the internet. Net neutrality matters."
    assert pp.remove_urls_emails_handles(keep) == keep
