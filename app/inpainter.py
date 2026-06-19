import logging
import cv2
import numpy as np
from PIL import Image
from app.schemas import Bbox

logger = logging.getLogger(__name__)

# --- Mask dilation constants (tune here to adjust residue coverage) ---
# Dilation = box_height * RATIO, capped at MAX_PX.
# This keeps small text tight and prevents large-title masks from bleeding
# into adjacent face/background pixels and over-loading LaMa.
MASK_DILATE_RATIO  = 0.15   # fraction of glyph height to expand
MASK_DILATE_MAX_PX = 6      # hard ceiling (px); prevents blur on photo regions

# Std-dev threshold for the ring pixels surrounding a text box.
# Ring std < this → background is solid colour → use flat fill (preserves labels/circles).
# Ring std ≥ this → photo/complex background → use LaMa.
RING_STD_FLAT_THRESH = 18

_lama = None


def _block_bg_color(crop_bgr: np.ndarray) -> tuple[int, int, int]:
    """Return the majority k-means cluster of the crop as BGR — the background color.

    Using the crop interior (not the outer ring) avoids sampling the photo
    background outside solid-colour blocks (red labels, white boxes, etc.).
    """
    if crop_bgr is None or crop_bgr.size < 4:
        return (255, 255, 255)
    px = crop_bgr.reshape(-1, 3).astype(np.float32)
    _, labels, centers = cv2.kmeans(
        px, 2, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0),
        3, cv2.KMEANS_PP_CENTERS,
    )
    counts = np.bincount(labels.flatten())
    bg_idx = int(np.argmax(counts))
    c = centers[bg_idx]
    return int(c[0]), int(c[1]), int(c[2])  # BGR


def _get_lama():
    global _lama
    if _lama is None:
        try:
            from simple_lama_inpainting import SimpleLama
            _lama = SimpleLama()
            logger.info("LaMa model loaded")
        except Exception as e:
            logger.warning("LaMa unavailable (%s); falling back to cv2.inpaint", e)
            _lama = False  # sentinel: tried and failed
    return _lama if _lama is not False else None


def warmup_lama() -> None:
    """Pre-load LaMa model at startup to avoid first-request latency."""
    _get_lama()


def is_flat_background(img: np.ndarray, mask: np.ndarray) -> bool:
    """Judge background type from the ring of pixels surrounding the mask.

    Measuring the ring (not the box interior) avoids text pixels inflating
    the variance and causing solid-colour backgrounds (red labels, circles)
    to be misclassified as complex/photo regions.
    """
    ring_big = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    ring = cv2.bitwise_and(ring_big, cv2.bitwise_not(mask))
    ys, xs = np.where(ring > 0)
    if len(xs) > 0:
        ring_px = img[ys, xs].astype(np.float32)
    else:
        # No ring pixels (box touches image edge) — fall back to mask interior
        ys_m, xs_m = np.where(mask > 0)
        if len(xs_m) == 0:
            return True
        ring_px = img[ys_m, xs_m].astype(np.float32)
    return float(ring_px.std(axis=0).mean()) < RING_STD_FLAT_THRESH


def _ring_color(src_img: np.ndarray, mask: np.ndarray) -> tuple[int, int, int]:
    """Sample the mean BGR color of the ring surrounding a mask region."""
    ring_big = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    ring = cv2.bitwise_and(ring_big, cv2.bitwise_not(mask))
    if ring.any():
        b, g, r, _ = cv2.mean(src_img, mask=ring)
    else:
        b, g, r, _ = cv2.mean(src_img, mask=mask)
    return int(b), int(g), int(r)


def _fill_photo(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Inpaint complex/photo backgrounds using LaMa; fall back to cv2 if unavailable."""
    lama = _get_lama()
    if lama is None:
        logger.debug("LaMa not available; using cv2.INPAINT_TELEA fallback")
        return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    pil_mask = Image.fromarray(mask)
    result_pil = lama(pil_img, pil_mask)
    return cv2.cvtColor(np.array(result_pil), cv2.COLOR_RGB2BGR)


def remove_text(
    image: np.ndarray,
    bboxes: list[Bbox],
    debug_mask_path: str | None = None,
) -> np.ndarray:
    if not bboxes:
        return image.copy()

    img_h, img_w = image.shape[:2]
    result = image.copy()

    flat_debug = np.zeros((img_h, img_w), dtype=np.uint8)
    photo_mask = np.zeros((img_h, img_w), dtype=np.uint8)

    for bb in bboxes:
        pts = np.array(bb, dtype=np.int32)
        xs, ys = pts[:, 0], pts[:, 1]
        box_h = int(ys.max() - ys.min())
        x1 = max(0, int(xs.min()))
        y1 = max(0, int(ys.min()))
        x2 = min(img_w, int(xs.max()))
        y2 = min(img_h, int(ys.max()))

        crop = image[y1:y2, x1:x2]

        # Dilate proportionally to glyph height, but cap at MAX_PX so large
        # titles don't create masks that swallow adjacent face/background pixels.
        dilate_px = int(min(max(box_h * MASK_DILATE_RATIO, 1), MASK_DILATE_MAX_PX))
        tmp = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.fillPoly(tmp, [pts], 255)
        if dilate_px > 0:
            tmp = cv2.dilate(tmp, np.ones((dilate_px, dilate_px), np.uint8), iterations=1)

        if is_flat_background(image, tmp):
            # Solid-colour region: fill with the in-block background colour
            # (majority k-means cluster of the crop interior).  This avoids
            # sampling the outer ring which can hit the dark photo background
            # outside solid colour blocks like red labels or white boxes.
            b, g, r = _block_bg_color(crop)
            result[tmp > 0] = [b, g, r]
            flat_debug = cv2.bitwise_or(flat_debug, tmp)
        else:
            # Photo/complex region: queue for LaMa batch inpainting
            photo_mask = cv2.bitwise_or(photo_mask, tmp)

    if debug_mask_path:
        vis = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        vis[flat_debug > 0] = (0, 255, 0)   # green = flat fill
        vis[photo_mask > 0] = (0, 0, 255)   # red = LaMa
        cv2.imwrite(debug_mask_path, vis)

    # Process all photo regions in one LaMa call (more efficient than per-block)
    if photo_mask.any():
        result = _fill_photo(result, photo_mask)

    return result
