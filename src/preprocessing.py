"""Text cleaning shared by training and inference.

The same ``clean_text`` function is applied to every training article and to
every article typed into the Streamlit app, so training-time and
inference-time preprocessing can never drift apart. Lowercasing and
punctuation stripping are then done inside the model by the Keras
``TextVectorization`` layer (``standardize="lower_and_strip_punctuation"``),
which is saved as part of each ``.keras`` model file.
"""
import html
import re

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
# AG News contains escaped sequences such as "\\" and HTML entities
# such as &#36; (dollar sign) and &quot;.
_BACKSLASH_RE = re.compile(r"\\+")


def clean_text(text) -> str:
    """Normalise one raw article string. Deterministic and side-effect free."""
    if text is None:
        return ""
    text = str(text)
    text = html.unescape(text)          # &#36; -> $, &quot; -> "
    text = _TAG_RE.sub(" ", text)       # drop any HTML tags
    text = _BACKSLASH_RE.sub(" ", text) # AG News escape artefacts
    text = text.replace("\xa0", " ")
    text = _WS_RE.sub(" ", text).strip()
    return text


def combine_title_description(title, description) -> str:
    """One sequence per article: headline followed by description."""
    parts = [clean_text(title), clean_text(description)]
    return " ".join(p for p in parts if p).strip()


def normalized_key(text: str) -> str:
    """Key used only for duplicate detection across partitions."""
    return re.sub(r"[^a-z0-9 ]", "", clean_text(text).lower()).strip()


def validate_article(text: str):
    """Return (ok, message). Used by the app before inference."""
    if text is None or not str(text).strip():
        return False, "Please enter a headline or article text first."
    words = re.findall(r"[A-Za-z]+", str(text))
    if len(words) < 3:
        return False, ("The text is too short to classify reliably. "
                       "Please enter at least a full headline or a few words of article text.")
    if len(str(text)) > 20000:
        return False, "The text is too long (20,000 character limit). Please shorten it."
    return True, ""
