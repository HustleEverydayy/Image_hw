import logging
from app.schemas import OcrBlock

logger = logging.getLogger(__name__)

MATH_CHARS = set("=+-*/^∫∑∏√≈≠≤≥±×÷∂∇()[]{}<>|αβγδεθλμπσφω")


def is_formula(text: str) -> bool:
    if not text.strip():
        return False
    ratio = sum(1 for c in text if c in MATH_CHARS or c.isdigit()) / len(text)
    return ratio > 0.25


def split(blocks: list[OcrBlock]) -> tuple[list[OcrBlock], list[OcrBlock]]:
    """Return (to_translate, formula_keep_as_is)."""
    to_translate: list[OcrBlock] = []
    to_keep: list[OcrBlock] = []
    for b in blocks:
        if is_formula(b.text):
            ratio = sum(1 for c in b.text if c in MATH_CHARS or c.isdigit()) / max(len(b.text), 1)
            logger.info("formula_filter SKIP (ratio=%.2f): %r", ratio, b.text[:60])
            to_keep.append(b)
        else:
            to_translate.append(b)
    if not to_keep:
        logger.info("formula_filter: no formula blocks detected")
    return to_translate, to_keep
