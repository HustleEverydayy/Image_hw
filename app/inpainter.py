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
FLAT_BG_STD_MAX      = 30     # K-means fallback: max per-channel std of bg cluster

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


def _flat_fill_color(crop_bgr: np.ndarray) -> tuple[bool, np.ndarray]:
    """Return (is_flat, fill_colour_BGR).

    For wide crops (aspect ratio > 2 — typical of horizontally-merged blocks like
    "COUPLE, FAMILLE, AMIS"), quantisation can fail because:
      - JPEG noise spreads similar whites across multiple 16-unit buckets.
      - A small concentrated colour (e.g. red from an adjacent block touching the
        bottom edge of the merged bbox) wins the bucket count even when it is a
        minority by area.

    Strategy:
      1. Sub-band majority vote (fast, works for most cases).
      2. K-means K=2 fallback (background vs text) — robust to JPEG variation and
         edge contamination; the majority cluster is the background.
    """
    if crop_bgr is None or crop_bgr.size < 9:
        return False, np.array([128, 128, 128])

    h, w = crop_bgr.shape[:2]

    if w > 2 * h:
        n_sub = min(5, max(2, w // max(h, 1)))
        step = w // n_sub
        flat_flags: list[bool] = []
        colors: list[np.ndarray] = []
        for i in range(n_sub):
            sc = crop_bgr[:, i * step: (i + 1) * step]
            if sc.size < 9:
                continue
            dom, ratio = dominant_color_ratio(sc)
            flat_flags.append(ratio >= FLAT_DOMINANT_RATIO)
            colors.append(dom)
        if flat_flags and sum(flat_flags) > len(flat_flags) / 2:
            flat_colors = [c for c, f in zip(colors, flat_flags) if f]
            return True, np.round(np.mean(flat_colors, axis=0)).astype(int)

        # Sub-band voting failed.  K-means K=2 on the full crop separates the
        # large background region from the smaller text/glyph region even when
        # the background colour varies due to JPEG compression or edge overlap.
        # Guard: require the majority cluster's per-channel std to be low so
        # that photo backgrounds (which always have a "majority" colour) are
        # not mistakenly classified as solid-colour regions.
        px = crop_bgr.reshape(-1, 3).astype(np.float32)
        if len(px) >= 4:
            _, labels, centers = cv2.kmeans(
                px, 2, None,
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0),
                3, cv2.KMEANS_PP_CENTERS,
            )
            flat_labels = labels.flatten()
            counts = np.bincount(flat_labels)
            bg_idx = int(np.argmax(counts))
            bg_frac = float(counts[bg_idx]) / len(flat_labels)
            bg_pixels = px[flat_labels == bg_idx]
            bg_std = float(bg_pixels.std(axis=0).mean())
            if bg_frac >= FLAT_DOMINANT_RATIO and bg_std <= FLAT_BG_STD_MAX:
                return True, centers[bg_idx].round().astype(int)

        return False, (colors[0] if colors else np.array([128, 128, 128]))

    dom, ratio = dominant_color_ratio(crop_bgr)
    return ratio >= FLAT_DOMINANT_RATIO, dom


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

        flat, dom_color = _flat_fill_color(crop)
        if flat:
            # Solid-colour block: fill with the dominant colour sampled from
            # the box interior.  For horizontally-merged wide blocks, the colour
            # is the mean of individual sub-band dominant colours.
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
