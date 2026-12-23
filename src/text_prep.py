import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")


def clean(text):
    """Lowercase words only, without email addresses. Anything with a digit is a reference number, date or size."""
    return " ".join(w for w in re.findall(r"[a-z0-9]+", EMAIL.sub(" ", text.lower())) if w.isalpha())
