"""National Drug Code (NDC) helpers.

FDA publishes 10-digit NDCs with hyphens in one of three layouts (4-4-2, 5-3-2, 5-4-1).
CMS files such as NADAC use an 11-digit 5-4-2 code without hyphens. To join the two,
pad the short segment with a leading zero.
"""
from __future__ import annotations

import re

_TARGET = (5, 4, 2)


def to_ndc11(code: str | float | None) -> str | None:
    """Convert any common NDC spelling to the 11-digit 5-4-2 form. Returns None if invalid."""
    if code is None:
        return None
    text = str(code).strip()
    if not text or text.lower() == "nan":
        return None
    if "-" in text:
        parts = text.split("-")
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            return None
        padded = [p.zfill(width) for p, width in zip(parts, _TARGET)]
        if any(len(p) != width for p, width in zip(padded, _TARGET)):
            return None
        return "".join(padded)
    digits = re.sub(r"\D", "", text)
    if len(digits) == 11:
        return digits
    if len(digits) < 11 and text.replace(".0", "").isdigit():
        # numbers read from CSV lose their leading zeros
        return digits.zfill(11)
    return None


def product_code(ndc11: str | None) -> str | None:
    """First 9 digits (labeler + product) identify a product regardless of package size."""
    return ndc11[:9] if ndc11 and len(ndc11) == 11 else None
