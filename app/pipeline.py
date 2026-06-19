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

# CJK detection for translation-quality check
_CJK_RE = re.compile(r"[一-鿿]")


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


def _translation_ok(src: str, out: str, target_lang: str) -> bool:
    """Return False when the translation is empty, unchanged, or missing CJK for zh targets."""
    out = out.strip()
    if not out:
        return False
    if out == src.strip():
        return False  # translator silently returned source → failure
    if target_lang.startswith("zh"):
        return _CJK_RE.search(out) is not None
    return True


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

    blocks = block_merger.merge(raw_blocks, img_h=img.shape[0])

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

    # ── RENDER CANDIDATES = high-confidence only ─────────────────────────────
    # Low-confidence boxes are erased but never drawn (avoids rendering OCR noise).
    render_candidates = [b for b in to_process if b.confidence >= OCR_CONF_MIN]

    logger.info(
        "Blocks: %d total, %d render candidates (conf≥%.2f)",
        len(to_process), len(render_candidates), OCR_CONF_MIN,
    )

    # ── TRANSLATE ────────────────────────────────────────────────────────────
    translator = _get_translator()
    translations: list[str] = []
    ok_flags: list[bool] = []

    for b in render_candidates:
        try:
            tr = translator.translate(b.text, target, source)
            ok = _translation_ok(b.text, tr, target)
        except Exception as e:
            logger.warning("Translation failed for %r: %s", b.text[:40], e)
            tr = ""
            ok = False

        if not ok:
            logger.info("Translation not accepted for %r → block will be left blank", b.text[:40])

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
