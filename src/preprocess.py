"""Text cleaning shared by both models.

Kept deliberately light so the same cleaning is applied to the TF-IDF baseline
and to the LSTM. Heavy normalization (stemming, stop-word removal) is left out
on purpose: the linear model handles it via TF-IDF weighting, and the LSTM
benefits from keeping the raw word order intact.
"""

import re

# Common HTML artifacts in the IMDB dataset (e.g. "<br /><br />").
_HTML = re.compile(r"<[^>]+>")
# Collapse anything that is not a letter, digit or apostrophe into a space.
_NON_WORD = re.compile(r"[^a-z0-9']+")
_MULTISPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, strip HTML tags and punctuation, and squeeze whitespace."""
    text = str(text).lower()
    text = _HTML.sub(" ", text)
    text = _NON_WORD.sub(" ", text)
    text = _MULTISPACE.sub(" ", text)
    return text.strip()
