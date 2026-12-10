"""Text preparation shared by training (ml/) and inference (pipeline.py).

Keeping it in one module guarantees both sides prepare text identically. It is
plain Python on purpose, so tests can import it without loading any model.
"""
import re

_URL = re.compile(r"http\S+|www\.\S+")
_HANDLE = re.compile(r"@\w+")
_NT = re.compile(r"\b(\w+)n't\b")
_NT_BARE = {
    "dont": "do not", "doesnt": "does not", "didnt": "did not", "isnt": "is not",
    "wasnt": "was not", "arent": "are not", "werent": "were not", "cant": "can not",
    "wont": "will not", "couldnt": "could not", "wouldnt": "would not",
    "shouldnt": "should not", "hasnt": "has not", "havent": "have not",
    "hadnt": "had not", "aint": "is not", "cannot": "can not",
}


def clean_for_sentiment(text):
    """Keeps what the old cleaner threw away: negations, '!' and '?', and
    function words. 'not good' stays two tokens, so bigrams can learn it."""
    t = str(text).lower().replace("’", "'").replace("‘", "'")
    t = _URL.sub(" ", t)
    t = _HANDLE.sub(" ", t)
    t = t.replace("can't", "can not").replace("won't", "will not")
    t = _NT.sub(r"\1 not", t)
    t = re.sub(r"[^a-z0-9!?'\s]", " ", t)
    t = re.sub(r"([!?])", r" \1 ", t)
    return " ".join(_NT_BARE.get(w, w) for w in t.split())


def light_clean(text):
    """Cleaning for the feedback-type model: keeps stopwords and question marks.
    Punctuation becomes a space so 'two-factor' stays two words."""
    t = str(text).lower().replace("’", "'").replace("‘", "'")
    t = _URL.sub("", t)
    t = _HANDLE.sub("", t)
    t = re.sub(r"[^a-z\s'?]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def duplicate_key(text):
    """Texts with the same key are treated as the same example, so they can
    never be split across training and test data."""
    t = re.sub(r"\{\{[^}]*\}\}", " ", str(text).lower())
    return " ".join(re.findall(r"[a-z]+", _HANDLE.sub(" ", _URL.sub(" ", t))))


_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


# Messages made only of these say nothing about an opinion or a need.
_FILLER = frozenset(
    "ok okay okk k kk hmm hm mm uh um idk yes no yeah yep nah hi hello hey test testing na nil none".split())

# Common words of other Latin-script languages, chosen not to collide with English.
_FOREIGN = frozenset("""
    est très et je suis le les une des ce pas avec mais c'est
    muy pero el los una está esto gracias porque
    und ist nicht sehr das ich aber ein eine
    não muito obrigado uma isso
    molto sono questo però della
    hai nahi bahut accha acha kya mera bhi
""".split())

_ENGLISH = frozenset(
    "the is are was were and but it this that my i you to of for with not very have has be on".split())


def _looks_foreign(text):
    """True when the text uses several non-English function words and no English ones."""
    words = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower())
    return not _ENGLISH.intersection(words) and len(_FOREIGN.intersection(words)) >= 2


def input_quality(text):
    """Returns None for usable text, otherwise the reason it cannot be analysed
    reliably: 'empty', 'unsupported_language', 'gibberish' or 'too_little_text'."""
    t = str(text).strip()
    letters = _LETTER.findall(t)
    if not letters:
        # Emoji-only feedback is handled by the normalizer before this check.
        return "empty"
    if sum(ch.isascii() for ch in letters) / len(letters) < 0.6:
        return "unsupported_language"
    if _looks_foreign(t):
        return "unsupported_language"
    words = re.findall(r"[a-z]+", t.lower())
    if words and all(_looks_random(w) for w in words):
        return "gibberish"
    if words and all(w in _FILLER for w in words) and all(ch.isascii() for ch in t):
        return "too_little_text"
    return None


def _looks_random(word):
    if len(word) < 5:
        return False
    if not re.search(r"[aeiouy]", word):
        return True
    if re.search(r"[^aeiouy]{5,}", word) and not re.search(r"(ngths|tchst|rchst)", word):
        return True
    return bool(re.search(r"(asdf|qwer|zxcv|hjkl|sdfg|dfgh)", word))
