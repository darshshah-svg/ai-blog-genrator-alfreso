import re
from typing import Optional


def strip_html(html: str) -> str:
    """Convert HTML to plain text by removing tags and normalizing whitespace."""
    if not isinstance(html, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def slugify(text: Optional[str], max_length: int = 50) -> str:
    """Generate a URL-friendly slug from text.
    - Lowercase
    - Replace spaces with hyphens
    - Remove invalid characters
    - Collapse repeated hyphens
    - Trim to max_length
    """
    if not text:
        return ""
    s = text.lower().strip()
    # Keep alphanumerics and spaces/hyphens
    s = re.sub(r"[^a-z0-9\-\s]", "", s)
    # Replace spaces with hyphens
    s = re.sub(r"\s+", "-", s)
    # Collapse multiple hyphens
    s = re.sub(r"-+", "-", s)
    return s[:max_length]
