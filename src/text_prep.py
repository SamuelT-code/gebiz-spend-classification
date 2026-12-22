import re


def clean(text):
    """Lowercase words only. Anything with a digit is a reference number, date or size."""
    return " ".join(w for w in re.findall(r"[a-z0-9]+", text.lower()) if w.isalpha())
