import logging
import os
import numpy as np
import cv2
from app import ocr, block_merger, formula_filter, inpainter, renderer
from app.schemas import OcrBlock, RenderItem
from app.translator import get_translator, Translator

logger = logging.getLogger(__name__)
_translator: Translator | None = None

LOW_CONF_THRESHOLD = 0.50  # blocks below this: inpaint but don't translate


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

    # Split: formula blocks stay untouched
    to_process, _formula_keep = formula_filter.split(blocks)

    # Further split by confidence: high-conf → translate+inpaint; low-conf → inpaint only
    high_conf: list[OcrBlock] = [b for b in to_process if b.confidence >= LOW_CONF_THRESHOLD]
    low_conf:  list[OcrBlock] = [b for b in to_process if b.confidence < LOW_CONF_THRESHOLD]

    if low_conf:
        logger.info("Low-confidence blocks (inpaint-only): %s",
                    [b.text[:30] for b in low_conf])

    if not to_process:
        logger.info("All blocks are formulas; returning original image")
        _, buf = cv2.imencode(".png", img)
        return buf.tobytes()

    # Translate only high-confidence blocks
    translator = _get_translator()
    translations = []
    for b in high_conf:
        try:
            tr = translator.translate(b.text, target, source)
        except Exception as e:
            logger.warning("Translation failed for '%s': %s", b.text, e)
            tr = b.text
        translations.append(tr)

    # Inpaint ALL text blocks (high+low conf, but not formulas)
    all_inpaint_bboxes = [b.bbox for b in high_conf] + [b.bbox for b in low_conf]
    debug_mask_path = os.environ.get("DEBUG_MASK_PATH")
    img_clean = inpainter.remove_text(img, all_inpaint_bboxes,
                                      debug_mask_path=debug_mask_path)

    # Render only high-confidence translations
    items = [
        RenderItem(
            text=tr,
            bbox=b.bbox,
            src_color_region=_crop(img, b.bbox),
            source_line_count=b.source_line_count,
        )
        for b, tr in zip(high_conf, translations)
    ]

    out = renderer.render(img_clean, items)
    _, buf = cv2.imencode(".png", out)
    return buf.tobytes()
