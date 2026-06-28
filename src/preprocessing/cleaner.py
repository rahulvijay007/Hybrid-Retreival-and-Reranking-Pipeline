from __future__ import annotations

import re
import unicodedata


def clean_text(text: str) -> str:
    """Remove HTML tags, normalize unicode, collapse whitespace."""
    # Strip HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Normalize unicode to NFC (consistent representation)
    text = unicodedata.normalize("NFC", text)
    # Remove control characters except newline and tab
    text = re.sub(r"[^\S\n\t]+", " ", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse multiple blank lines into one
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
