import logging
import os
import cv2
import numpy as np
from paddleocr import PaddleOCR
from app.schemas import OcrBlock

logger = logging.getLogger(__name__)

_LANG = os.environ.get("OCR_LANG", "french")
_ocr_instance: PaddleOCR | None = None

# --- Detection tuning constants (adjust here, not buried in code) ---
# Higher limit_side_len → smaller text is caught (default PaddleOCR 960)
OCR_DET_LIMIT_SIDE_LEN  = 1536
# det_thresh: lower = more candidate pixels recalled as text
OCR_DET_DB_THRESH       = 0.2
# box_thresh: confidence gate on box acceptance; 0.4 balances recall vs. noise
OCR_DET_DB_BOX_THRESH   = 0.4
# unclip_ratio: controls how much each detected box expands outward.
# Keep near default (1.5) — recall is handled by thresh/resolution, not inflation.
# Inflating this causes oversized masks → LaMa blurs large face/background areas.
OCR_DET_DB_UNCLIP_RATIO = 1.6


def _get_ocr() -> PaddleOCR:
    global _ocr_instance
    if _ocr_instance is None:
        _ocr_instance = PaddleOCR(
            use_textline_orientation=True,
            lang=_LANG,
            ocr_version="PP-OCRv5",
            device="gpu",
            text_det_limit_side_len=OCR_DET_LIMIT_SIDE_LEN,
            text_det_thresh=OCR_DET_DB_THRESH,
            text_det_box_thresh=OCR_DET_DB_BOX_THRESH,
            text_det_unclip_ratio=OCR_DET_DB_UNCLIP_RATIO,
        )
    return _ocr_instance


def bbox_to_xyxy(bbox: list[tuple[int, int]]) -> tuple[int, int, int, int]:
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def run(image: np.ndarray) -> list[OcrBlock]:
    ocr = _get_ocr()
    results = ocr.predict(image)
    blocks: list[OcrBlock] = []
    if not results:
        return blocks
    result = results[0]
    texts = result.get("rec_texts", [])
    scores = result.get("rec_scores", [])
    polys = result.get("rec_polys", [])
    for text, score, poly in zip(texts, scores, polys):
        if not text or not text.strip():
            continue
        bbox = [(int(p[0]), int(p[1])) for p in poly]
        blocks.append(OcrBlock(text=text, bbox=bbox, confidence=float(score)))
    logger.info("OCR detected %d blocks", len(blocks))
    return blocks


def save_debug_image(image: np.ndarray, blocks: list[OcrBlock], path: str) -> None:
    """Draw all OCR bboxes + labels onto a copy of image and save to path."""
    from PIL import Image, ImageDraw, ImageFont

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)

    font_path = os.path.join(os.path.dirname(__file__), "..", "assets", "fonts",
                             "NotoSansTC-Regular.otf")
    try:
        font = ImageFont.truetype(font_path, 14)
    except Exception:
        font = ImageFont.load_default()

    for i, block in enumerate(blocks):
        pts_xy = [(p[0], p[1]) for p in block.bbox]
        # Green for confident, orange for low-confidence
        color = (0, 220, 0) if block.confidence >= 0.5 else (255, 140, 0)
        draw.polygon(pts_xy, outline=color)

        x1 = min(p[0] for p in block.bbox)
        y1 = min(p[1] for p in block.bbox)
        label = f"#{i} {block.confidence:.2f} {block.text[:25]}"
        # White background chip for readability
        bbox_lbl = draw.textbbox((x1, max(0, y1 - 17)), label, font=font)
        draw.rectangle(bbox_lbl, fill=(0, 0, 0, 160))
        draw.text((x1, max(0, y1 - 17)), label, font=font, fill=color)

    out = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, out)
    logger.info("OCR debug image saved to %s", path)
