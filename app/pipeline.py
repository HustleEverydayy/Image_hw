import logging
import os
import re
import numpy as np
import cv2
from app import ocr, block_merger, formula_filter, inpainter, renderer
from app.schemas import OcrBlock, RenderItem
from app.translator import get_translator, Translator

logger = logging.getLogger(__name__)
_translator: Translator | None = None

# Render-gate: blocks with confidence below this are erased but never drawn.
# Raise to suppress noisy low-contrast detections; lower to keep more text.
OCR_CONF_MIN = 0.60

# IoU threshold for duplicate-box suppression on the render set.
# Overlapping boxes above this value are considered the same text region;
# only the highest-confidence one is kept for rendering.
IOU_DEDUP_THRESH = 0.40

# --- Translation-quality constants ---
# Max Latin characters allowed to remain in a zh translation.
# Covers short brand abbreviations (e.g. "A型") but blocks half-translated French.
PARTIAL_LATIN_TOLERANCE = 2
_CJK_RE   = re.compile(r"[一-鿿]")
_LATIN_RE = re.compile(r"[A-Za-zÀ-ÿ]")

# Injected into the retry prompt when the first attempt fails quality check.
_RETRY_INSTRUCTION = (
    "Translate EVERYTHING into Traditional Chinese, including "
    "single words, ALL-CAPS labels and headings. Output ONLY "
    "Traditional Chinese characters, leave NO source-language words."
)

# For short labels/single words: injected on the FIRST attempt so the LLM
# knows not to echo the source word back.
SINGLE_WORD_MAX_LEN = 12
_SHORT_PHRASE_INSTRUCTION = (
    "This is a short label or single word. Translate its meaning into "
    "Traditional Chinese — do NOT keep the original word in any language."
)


def _get_translator() -> Translator:
    global _translator
    if _translator is None:
        _translator = get_translator()
    return _translator


def _crop(image: np.ndarray, bbox: list[tuple[int, int]]) -> np.ndarray:
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    x1, y1 = max(0, min(xs)), max(0, min(ys))
    x2, y2 = min(image.shape[1], max(xs)), min(image.shape[0], max(ys))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    return image[y1:y2, x1:x2]


def _xyxy(block: OcrBlock) -> tuple[int, int, int, int]:
    xs = [p[0] for p in block.bbox]
    ys = [p[1] for p in block.bbox]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def _iou(a: OcrBlock, b: OcrBlock) -> float:
    ax0, ay0, ax1, ay1 = _xyxy(a)
    bx0, by0, bx1, by1 = _xyxy(b)
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(ix1 - ix0, 0) * max(iy1 - iy0, 0)
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / max(union, 1)


def _dedup_boxes(blocks: list[OcrBlock]) -> list[OcrBlock]:
    """NMS-style dedup: keep highest-confidence box when IoU > IOU_DEDUP_THRESH."""
    sorted_blocks = sorted(blocks, key=lambda b: b.confidence, reverse=True)
    kept: list[OcrBlock] = []
    for block in sorted_blocks:
        if all(_iou(block, k) < IOU_DEDUP_THRESH for k in kept):
            kept.append(block)
    return kept


def _translation_ok(src: str, out: str, target_lang: str) -> bool:
    """Return False when the output is empty, unchanged, or fails language-specific checks."""
    out = out.strip()
    if not out:
        return False
    if out == src.strip():
        return False  # translator returned source unchanged → silent failure
    if target_lang.startswith("zh"):
        if _CJK_RE.search(out) is None:
            return False  # no CJK at all: completely untranslated
        latin_count = len(_LATIN_RE.findall(out))
        if latin_count > PARTIAL_LATIN_TOLERANCE:
            return False  # half-translated: too many source-language chars remain
        return True
    return True


def _translate_with_retry(
    translator: Translator,
    text: str,
    target: str,
    source: str | None,
) -> tuple[str, bool]:
    """Translate with one automatic retry using a stricter prompt on quality failure."""
    short = len(text.strip()) <= SINGLE_WORD_MAX_LEN
    first_extra = _SHORT_PHRASE_INSTRUCTION if short else None
    try:
        out = translator.translate(text, target, source, extra_instruction=first_extra)
        if not _translation_ok(text, out, target):
            logger.info("Quality check failed for %r, retrying with stricter prompt", text[:40])
            out = translator.translate(text, target, source,
                                       extra_instruction=_RETRY_INSTRUCTION)
        ok = _translation_ok(text, out, target)
        if not ok:
            logger.info("Still failed after retry for %r → block will be left blank", text[:40])
    except Exception as e:
        logger.warning("Translation exception for %r: %s", text[:40], e)
        out = ""
        ok = False
    return out, ok


def translate_image(image_bytes: bytes, target: str, source: str | None) -> bytes:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Cannot decode image")

    raw_blocks = ocr.run(img)

    ocr_debug_path = os.environ.get("DEBUG_OCR_PATH")
    if ocr_debug_path and raw_blocks:
        ocr.save_debug_image(img, raw_blocks, ocr_debug_path)

    if not raw_blocks:
        logger.info("OCR found nothing; returning original image")
        _, buf = cv2.imencode(".png", img)
        return buf.tobytes()

    blocks = block_merger.merge(raw_blocks, img_h=img.shape[0], img=img)

    # Formula blocks stay untouched; everything else enters the erase pipeline.
    to_process, _formula_keep = formula_filter.split(blocks)

    if not to_process:
        logger.info("All blocks are formulas; returning original image")
        _, buf = cv2.imencode(".png", img)
        return buf.tobytes()

    # ── MASK SET = all detected non-formula blocks ──────────────────────────
    # Erase every detected box regardless of confidence or translation outcome.
    # This is the only way to guarantee zero residual source text.
    all_inpaint_bboxes = [b.bbox for b in to_process]

    # ── RENDER CANDIDATES = high-confidence, NMS-deduped ─────────────────────
    # Low-confidence boxes are erased but never drawn (avoids rendering OCR noise).
    # Dedup removes duplicate detections that would stack translated glyphs.
    render_candidates = [b for b in to_process if b.confidence >= OCR_CONF_MIN]
    render_candidates = _dedup_boxes(render_candidates)

    logger.info(
        "Blocks: %d total, %d render candidates after conf(≥%.2f)+dedup",
        len(to_process), len(render_candidates), OCR_CONF_MIN,
    )

    # ── TRANSLATE ────────────────────────────────────────────────────────────
    translator = _get_translator()
    translations: list[str] = []
    ok_flags: list[bool] = []

    for b in render_candidates:
        tr, ok = _translate_with_retry(translator, b.text, target, source)
        translations.append(tr)
        ok_flags.append(ok)

    # ── INPAINT ──────────────────────────────────────────────────────────────
    debug_mask_path = os.environ.get("DEBUG_MASK_PATH")
    img_clean = inpainter.remove_text(img, all_inpaint_bboxes,
                                      debug_mask_path=debug_mask_path)

    # ── RENDER ───────────────────────────────────────────────────────────────
    # Iron rule: only render blocks where translation succeeded.
    # Failed blocks are already erased above — they stay blank, never show source text.
    items = [
        RenderItem(
            text=tr,
            bbox=b.bbox,
            src_color_region=_crop(img, b.bbox),
            source_line_count=b.source_line_count,
        )
        for b, tr, ok in zip(render_candidates, translations, ok_flags)
        if ok
    ]

    out = renderer.render(img_clean, items)
    _, buf = cv2.imencode(".png", out)
    return buf.tobytes()
