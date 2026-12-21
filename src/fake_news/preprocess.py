"""Text cleaning and preprocessing.

Two layers, applied in this order:

1. **De-leaking** (``remove_leakage``, ``clean_title``): removes the source
   fingerprints approved in step 2 (Reuters datelines, photo credits, URLs,
   e-mails, @handles, site sign-offs, site-name title suffixes, media tags) and
   normalizes quotes/apostrophes. Case is kept, so the result can be re-audited
   with ``fake_news.leakage``.
2. **Normalization** (``normalize``): lowercasing, number and punctuation
   handling, and optional stopword removal and lemmatization (flags).

``preprocess_text`` runs both layers. ``preprocess_frame`` applies them to a DataFrame.
"""

from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass, fields
from functools import lru_cache
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ============================================================ layer 1: de-leaking

# --- HTML
_HTML_TAG = re.compile(r"<[a-zA-Z/!][^>]{0,200}>")

# --- quotes / apostrophes (T6)
_QUOTE_MAP = str.maketrans(
    {
        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u00ab": '"', "\u00bb": '"',
        "\u2018": "'", "\u2019": "'", "\u201b": "'", "\u00b4": "'", "`": "'",
    }
)
_APOSTROPHE = re.compile(r"(?<=\w)'(?=\w)")  # an apostrophe inside a word: Trump's, don't

# --- Reuters (T1)
_REUTERS_DATELINE = re.compile(r"^\s*[A-Z][A-Za-z .,'/-]{0,40}\(Reuters\)\s*[-\u2013\u2014]?\s*")
_REUTERS_TAG = re.compile(r"\(Reuters\)\s*[-\u2013\u2014]?\s*")

# --- photo credits / media boilerplate (T2)
_PHOTO_CREDITS = [
    # "Featured image(s) via ..." credits; a lowercase "featured images of Trump" in a
    # sentence is content, so lowercase needs a credit word right after it
    re.compile(r"(?:(?i:featured image[sd]?)\s*(?:via|courtesy|credit|by|:)|Featured [Ii]mage[sd]?\b)[^\n.]{0,100}\.?"),
    re.compile(r"(?i)photo(?:graph)?\s+(?:via|by|credit:?|courtesy of)\s+[^\n.)]{0,60}[.)]?"),
    # "Drew Angerer/Getty Images": only capitalised name words before the slash
    re.compile(r"(?:\b(?:via|by)\s+)?(?:[A-Z][\w.'-]*\s+){0,4}[A-Z][\w.'-]*\s*/\s*Getty Images\.?"),
    re.compile(r"Getty Images\.?"),
    re.compile(r"(?i)(?:(?:video|image)\s+(?:via\s+)?)?screen ?(?:capture|grab|shot)s?\b"),
]

# --- URLs, e-mails, handles (T3, T4, T5)
_URL = re.compile(
    r"(?i)https?://\S+|www\.\S+|bit\.ly/\S+|pic\.twitter\.com/\S+"
    r"|\b[\w-]+\.(?:com|org|net|tv|co\.uk)\b(?:/\S*)?"
)
# Real-class scrapers (NYT, Breitbart) stored domains with a space: "nytimes. com",
# "pic. twitter. com/x". Lowercase TLD only, so "the internet. Net neutrality" is safe.
_SPACED_DOMAIN = re.compile(r"\bpic\.\s?twitter(?:\.\s?com)?(?:/\S*)?|\b[\w-]+\.\s(?:com|org|net)\b(?:/\S*)?")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.\s?[a-z]{2,})+")
_HANDLE = re.compile(r"(?<![\w.])@\s?\w{2,}")

# --- site banners and sign-offs (T5)
_SIGNOFFS = [
    # "Follow X on Twitter ..." up to the end of its sentence (or of the text); if that
    # is too far, only the handle. Never stop mid-word ("... at Facebook" -> "ook").
    re.compile(r"(?i)(?:you can\s+)?follow\s+[^\n.]{0,60}?\bon\s+twitter\b(?:[^\n.]{0,100}(?:\.|$)|\s*@\s?\w+)?"),
    # only the 21WIRE banner, never ordinary phrases like "become a member of NATO"
    re.compile(r"(?i)(?:support 21wire\s*)?(?:subscribe\s*&\s*)?becom(?:e|ing) a member\s*@\s*21wire(?:\.\s?tv)?"),
    re.compile(r"(?i)support 21wire"),
    re.compile(r"(?i)21st century wire(?: says)?|21wire"),
    # --- found by the step-3 re-audit (repeated, single-class openings/endings)
    # Reuters: sponsor notes, credit lines, tweet disclaimer (real class)
    re.compile(r"(?i)this article was funded in part by sap\.?"),
    re.compile(r"(?i)it was independently created by the reuters editorial staff\.?"),
    re.compile(r"(?i)sap had no editorial involvement in its creation or production\.?"),
    re.compile(r"(?i)sap is the sponsor of this coverage[^.\n]{0,120}\.?"),
    re.compile(r"\((?:Additional )?(?:[Rr]eporting|Writing|Editing) by [^()]{0,300}\)"),
    re.compile(r"(?i)the opinions expressed are his own\. reuters has not edited the statements"
               r" or confirmed their accuracy\.?"),
    # NYT briefing newsletter, Breitbart author bios, "X contributed to this report" (real class)
    re.compile(r"(?i)\(?want to get this briefing by email\? here s the \.?\)?"),
    re.compile(r"(?i)what did you like\? what do you want to see here\? let us know at\s*\.?"),
    re.compile(r"(?i)reach (?:him|her) directly at\s*\.?"),
    re.compile(r"(?i)(?:he|she) is a founding member of the breitbart texas team\.?"),
    # fake-class site footers and banners
    re.compile(r"(?i)tune in to the alternate current radio network(?: \(acr\))?|alternate current radio(?: network)?(?: \(acr\))?"),
    re.compile(r"(?i)(?:please )?like and share this(?: story| article| post)?[^.\n]{0,40}\.?"),
    re.compile(r"(?i)read more:? ?daily mail"),
    re.compile(r"READ MORE [A-Z0-9' &-]{1,60} NEWS AT:?\s*(?:[A-Z0-9][\w']*\s?){0,5}Files"),
    re.compile(r"(?i)support our work by subscribing(?: (?:&|and) becom(?:e|ing) a member)?(?: at)?(?:\s*\.?\s*tv\b)?"),
]

# Patterns that start with an open-ended span (the whole sentence before a fixed
# phrase) are slow to try at every position, so each runs only on texts that
# contain its keyword: (keyword, pattern).
_GUARDED_SIGNOFFS = [
    ("Regnery", re.compile(r"[^.\n]{0,150}\bis available from Regnery\b[^.\n]{0,40}\.?")),
    ("contributed to this report", re.compile(r"[^.\n]{0,80}\bcontributed to this report\.?")),
    ("appeared first on", re.compile(r"(?i)the post\b[^\n]{0,200}? appeared first on [^.\n]{1,40}\.?")),
]

# --- titles (H1, H2)
_TITLE_SUFFIX = re.compile(r"\s[-|\u2013\u2014]\s[^-|\u2013\u2014]{2,40}$")
# The Onion titles carry two suffixes ("X - The Onion - America's Finest News Source")
_TITLE_ONION = re.compile(r"\s[-|\u2013\u2014]\sThe Onion$")
_TITLE_MEDIA_TAG = re.compile(
    r"(?i)[\[(](?:video|videos|watch|image|images|tweet|tweets|photo|photos)[\])]"
)

_SPACES = re.compile(r"[ \t\r\f\v]+")
_MANY_NEWLINES = re.compile(r"\s*\n\s*")


def strip_html(text: str) -> str:
    """Decode HTML entities (``&amp;`` -> ``&``) and remove tags (``<b>``)."""
    return _HTML_TAG.sub(" ", html.unescape(text))


def normalize_quotes(text: str) -> str:
    """Turn curly quotes into straight ones, then every in-word apostrophe into a space.

    After this, ``Trump's``, ``Trump’s`` and the scraped ``Trump s`` are all
    ``Trump s``, and ``don't`` / ``don’t`` / ``don t`` are all ``don t``, so the
    way a source stored apostrophes no longer tells the classes apart.
    """
    return _APOSTROPHE.sub(" ", text.translate(_QUOTE_MAP))


def remove_reuters_tags(text: str) -> str:
    """Remove a leading ``CITY (Reuters) -`` dateline and any other ``(Reuters)`` tag."""
    return _REUTERS_TAG.sub("", _REUTERS_DATELINE.sub("", text))


def remove_photo_credits(text: str) -> str:
    """Remove photo-credit and screen-capture boilerplate."""
    for pattern in _PHOTO_CREDITS:
        text = pattern.sub(" ", text)
    return text


def remove_urls_emails_handles(text: str) -> str:
    """Remove e-mail addresses, URLs/domain names and @handles (in that order).

    E-mails go first, otherwise the handle regex would eat their ``@domain`` part.
    """
    text = _EMAIL.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _SPACED_DOMAIN.sub(" ", text)
    return _HANDLE.sub(" ", text)


def remove_signoffs(text: str) -> str:
    """Remove site banners and author sign-offs (21WIRE banners, 'Follow X on Twitter')."""
    for pattern in _SIGNOFFS:
        text = pattern.sub(" ", text)
    for keyword, pattern in _GUARDED_SIGNOFFS:
        if keyword in text:
            text = pattern.sub(" ", text)
    return text


def tidy_whitespace(text: str) -> str:
    """Collapse runs of spaces and blank lines, and trim the ends."""
    text = _SPACES.sub(" ", text)
    text = _MANY_NEWLINES.sub("\n", text)
    return text.strip()


def remove_leakage(text: object) -> str:
    """Apply every approved de-leaking step to an article body. Case is preserved.

    Order matters: HTML first (it can hide other patterns), then quotes (the
    regexes below expect straight quotes). E-mails go before sign-offs, otherwise
    "Follow him on Twitter ... email him at x@breitbart. com" is cut in the middle
    of the address and leaves "eitbart. com" behind. Sign-offs go before URLs and
    handles (the 21WIRE banner contains a handle and a site name).
    """
    if not isinstance(text, str):
        return ""
    text = strip_html(text)
    text = normalize_quotes(text)
    text = remove_reuters_tags(text)
    text = remove_photo_credits(text)
    text = _EMAIL.sub(" ", text)
    text = remove_signoffs(text)
    text = remove_urls_emails_handles(text)
    return tidy_whitespace(text)


def clean_title(title: object) -> str:
    """De-leak a title: site-name suffix (H1) and media tags (H2), plus the body steps."""
    if not isinstance(title, str):
        return ""
    title = strip_html(title).translate(_QUOTE_MAP)
    title = _TITLE_MEDIA_TAG.sub(" ", title)
    title = tidy_whitespace(title)
    title = _TITLE_ONION.sub("", _TITLE_SUFFIX.sub("", title))
    return remove_leakage(title)


# ============================================================ layer 2: normalization


@dataclass(frozen=True)
class PreprocessOptions:
    """Flags for :func:`normalize`. Defaults match ``configs/config.yaml``.

    Attributes:
        lowercase: Convert to lower case.
        numbers: ``"keep"``, ``"token"`` (every digit run becomes ``0``), or ``"remove"``.
        punctuation: ``"keep"``, ``"remove"``, or ``"keep_excl_q"`` (remove everything
            except ``!`` and ``?``, which become separate tokens).
        remove_stopwords: Drop very common words (``the``, ``and``...).
        lemmatize: Reduce words to their dictionary form (``articles`` -> ``article``).
    """

    lowercase: bool = True
    numbers: str = "keep"
    punctuation: str = "keep_excl_q"
    remove_stopwords: bool = False
    lemmatize: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> PreprocessOptions:
        """Build options from a config dict, ignoring unknown keys."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


STOPWORDS: frozenset[str] = frozenset(ENGLISH_STOP_WORDS)
_TOKEN = re.compile(r"[^\W_]+|[!?]")
_DIGITS = re.compile(r"\d+")
_NON_WORD_EXCEPT_EQ = re.compile(r"[^\w\s!?]|_")
_NON_WORD = re.compile(r"[^\w\s]|_")
_EXCL_Q = re.compile(r"([!?])")


def tokenize(text: str) -> list[str]:
    """Split text into word tokens (letters/digits) plus ``!`` and ``?`` as their own tokens.

    Example: ``"Wow!! It's 2016"`` -> ``["Wow", "!", "!", "It", "s", "2016"]``.
    """
    return _TOKEN.findall(text)


def ensure_wordnet() -> None:
    """Make sure NLTK's WordNet data is available, downloading it once if needed.

    WordNet is a lexical resource (a dictionary), not a dataset. It goes to the
    folder in the ``NLTK_DATA`` environment variable if set, else NLTK's default.
    """
    import nltk

    target = os.environ.get("NLTK_DATA")
    if target and target not in nltk.data.path:
        nltk.data.path.insert(0, target)
    try:
        nltk.data.find("corpora/wordnet.zip")
    except LookupError:
        nltk.download("wordnet", download_dir=target, quiet=True)
        nltk.download("omw-1.4", download_dir=target, quiet=True)


@lru_cache(maxsize=None)
def _lemma(word: str) -> str:
    lem = _lemmatizer()
    # Without part-of-speech tags, WordNet guesses "noun" and turns "was" into "wa"
    # and "has" into "ha". Trying the verb form first, and skipping short words and
    # stopwords, avoids most of these errors.
    if len(word) <= 3 or word in STOPWORDS or not word.isalpha():
        return word
    verb = lem.lemmatize(word, pos="v")
    return verb if verb != word else lem.lemmatize(word, pos="n")


@lru_cache(maxsize=1)
def _lemmatizer() -> Any:
    from nltk.stem import WordNetLemmatizer

    ensure_wordnet()
    return WordNetLemmatizer()


def normalize(text: str, opts: PreprocessOptions = PreprocessOptions()) -> str:
    """Lowercase and handle numbers, punctuation, stopwords and lemmas.

    Returns a single string of space-separated tokens (newlines removed), ready
    for a vectorizer.
    """
    if opts.lowercase:
        text = text.lower()
    if opts.numbers == "token":
        text = _DIGITS.sub("0", text)
    elif opts.numbers == "remove":
        text = _DIGITS.sub(" ", text)
    if opts.punctuation == "remove":
        text = _NON_WORD.sub(" ", text)
    elif opts.punctuation == "keep_excl_q":
        text = _EXCL_Q.sub(r" \1 ", _NON_WORD_EXCEPT_EQ.sub(" ", text))
    tokens = text.split()
    if opts.remove_stopwords:
        tokens = [t for t in tokens if t.lower() not in STOPWORDS]
    if opts.lemmatize:
        tokens = [_lemma(t) for t in tokens]
    return " ".join(tokens)


# ============================================================ full pipeline


def preprocess_text(text: object, opts: PreprocessOptions = PreprocessOptions()) -> str:
    """De-leak then normalize one article body."""
    return normalize(remove_leakage(text), opts)


def preprocess_frame(
    df: pd.DataFrame,
    opts: PreprocessOptions = PreprocessOptions(),
    title_col: str = "title",
    text_col: str = "text",
) -> pd.DataFrame:
    """Return a new DataFrame with de-leaked and normalized title/text columns.

    Added columns:
        ``title_deleaked``, ``text_deleaked``: case-preserving, leakage removed
        ``title_clean``, ``text_clean``: normalized versions
        ``content_clean``: ``title_clean + " " + text_clean`` (the model input, H3)
    """
    out = df.copy()
    out["title_deleaked"] = out[title_col].map(clean_title)
    out["text_deleaked"] = out[text_col].map(remove_leakage)
    out["title_clean"] = out["title_deleaked"].map(lambda s: normalize(s, opts))
    out["text_clean"] = out["text_deleaked"].map(lambda s: normalize(s, opts))
    out["content_clean"] = (out["title_clean"] + " " + out["text_clean"]).str.strip()
    return out


def vocabulary(texts: pd.Series, lowercase: bool = False) -> set[str]:
    """Set of distinct tokens (see :func:`tokenize`) over a corpus."""
    vocab: set[str] = set()
    for t in texts.fillna("").astype(str):
        vocab.update(tokenize(t.lower() if lowercase else t))
    return vocab
