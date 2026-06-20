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

# Dominant-colour ratio thresholds for flat-block detection.
# Check the box INTERIOR: if one quantised colour bucket covers ≥ FLAT_DOMINANT_RATIO
# of all pixels (within FLAT_COLOR_TOLERANCE distance), it's a solid-colour block.
# Photos/faces never have a single colour this dominant.
FLAT_DOMINANT_RATIO   = 0.40   # pixel fraction threshold; raise → stricter (fewer flat)
FLAT_COLOR_TOLERANCE  = 35     # L2 distance in BGR to group pixels into the bucket

_lama = None


def dominant_color_ratio(crop_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (dominant BGR colour, fraction of pixels near that colour).

    Quantises to 16-unit buckets, finds the most-common bucket, then computes
    the real mean of pixels within FLAT_COLOR_TOLERANCE of that bucket centre.
    """
    px = crop_bgr.reshape(-1, 3).astype(np.int32)
    q = (px // 16) * 16
    colors, counts = np.unique(q, axis=0, return_counts=True)
    dom_bucket = colors[np.argmax(counts)]
    dist = np.linalg.norm(px - dom_bucket, axis=1)
    near_mask = dist < FLAT_COLOR_TOLERANCE
    ratio = float(near_mask.mean())
    near = px[near_mask]
    dom_real = near.mean(axis=0).astype(int) if len(near) else dom_bucket
    return dom_real, ratio


def is_flat_block(crop_bgr: np.ndarray) -> bool:
    """True when the box interior has a single dominant colour (solid-colour background).

    Checks the crop INTERIOR so even if the outer ring hits the photo background
    (as with a red label overlaid on a photo), the decision is still correct.
    """
    if crop_bgr is None or crop_bgr.size < 9:
        return False
    _, ratio = dominant_color_ratio(crop_bgr)
    return ratio >= FLAT_DOMINANT_RATIO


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

        if is_flat_block(crop):
            # Solid-colour block: fill with the dominant colour sampled from
            # the box interior (avoids reading the photo background outside
            # the label/white-box boundary).
            dom_color, _ = dominant_color_ratio(crop)
            result[tmp > 0] = [int(dom_color[0]), int(dom_color[1]), int(dom_color[2])]
            flat_debug = cv2.bitwise_or(flat_debug, tmp)
        else:
            # Photo/complex region: queue for LaMa batch inpainting.
            photo_mask = cv2.bitwise_or(photo_mask, tmp)

    if debug_mask_path:
        vis = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        vis[flat_debug > 0] = (0, 0, 255)   # red   = flat-fill (solid colour block)
        vis[photo_mask > 0] = (0, 255, 0)   # green = LaMa      (photo/complex region)
        cv2.imwrite(debug_mask_path, vis)

    # Process all photo regions in one LaMa call (more efficient than per-block)
    if photo_mask.any():
        result = _fill_photo(result, photo_mask)

    return result
