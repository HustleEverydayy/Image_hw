import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

from app.schemas import RenderItem

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "fonts")
NOTO_TC = os.path.join(ASSETS_DIR, "NotoSansTC-Regular.otf")

FALLBACK_FONT = NOTO_TC  # Noto supports Latin too


def _aabb(bbox: list[tuple[int, int]]) -> tuple[int, int, int, int]:
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def _measure_width(text: str, font: ImageFont.FreeTypeFont) -> int:
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0]


def block_bg_and_text_color(
    crop_bgr: np.ndarray,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Estimate (bg_rgb, text_rgb) entirely from pixels inside the crop.

    Uses k-means(k=2): majority cluster = background, minority = text strokes.
    Both colours returned as RGB tuples suitable for PIL drawing.
    """
    if crop_bgr is None or crop_bgr.size < 4:
        return (255, 255, 255), (0, 0, 0)

    px = crop_bgr.reshape(-1, 3).astype(np.float32)

    if len(px) < 4:
        mean_bgr = px.mean(axis=0)
        lum = 0.114 * mean_bgr[0] + 0.587 * mean_bgr[1] + 0.299 * mean_bgr[2]
        if lum < 128:
            return (0, 0, 0), (255, 255, 255)
        return (255, 255, 255), (0, 0, 0)

    _, labels, centers = cv2.kmeans(
        px, 2, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0),
        3, cv2.KMEANS_PP_CENTERS,
    )
    counts = np.bincount(labels.flatten())
    bg_idx = int(np.argmax(counts))   # majority = background
    tx_idx = int(np.argmin(counts))   # minority = text strokes

    def _to_rgb(arr: np.ndarray) -> tuple[int, int, int]:
        b, g, r = int(arr[0]), int(arr[1]), int(arr[2])
        return (r, g, b)

    return _to_rgb(centers[bg_idx]), _to_rgb(centers[tx_idx])


def _is_cjk(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if 0x4E00 <= cp <= 0x9FFF or 0x3000 <= cp <= 0x303F or 0xFF00 <= cp <= 0xFFEF:
            return True
    return False


def _force_split(text: str, min_lines: int) -> list[str]:
    """
    Split text into exactly min_lines groups as evenly as possible.
    CJK: split by characters; Latin: split by words.
    """
    if _is_cjk(text):
        chars = list(text)
        n = len(chars)
        if n <= min_lines:
            return [c for c in chars if c] or [text]
        lines: list[str] = []
        start = 0
        for line_idx in range(min_lines):
            remaining_lines = min_lines - line_idx
            remaining_chars = n - start
            line_len = max(1, -(-remaining_chars // remaining_lines))  # ceiling division
            chunk = "".join(chars[start : start + line_len])
            if chunk:
                lines.append(chunk)
            start += line_len
            if start >= n:
                break
        return lines or [text]
    else:
        words = text.split()
        n_words = len(words)
        if n_words <= 1:
            return [text]
        lines = []
        start = 0
        for line_idx in range(min_lines):
            remaining_lines = min_lines - line_idx
            remaining_words = n_words - start
            if remaining_words <= 0:
                break
            count = max(1, -(-remaining_words // remaining_lines))
            chunk = " ".join(words[start : start + count])
            if chunk:
                lines.append(chunk)
            start += count
        return lines or [text]


def _wrap_text(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_w: int,
    min_lines: int = 1,
) -> list[str]:
    """
    Wrap text to fit within max_w pixels per line.
    If min_lines > 1 and the natural wrap produces fewer lines,
    force-split into at least min_lines groups.
    """
    if _is_cjk(text):
        lines, cur = [], ""
        for ch in text:
            if _measure_width(cur + ch, font) <= max_w:
                cur += ch
            else:
                if cur:
                    lines.append(cur)
                cur = ch
        if cur:
            lines.append(cur)
        natural = lines or [text]
    else:
        words = text.split()
        lines, cur = [], ""
        for word in words:
            trial = (cur + " " + word).strip()
            if _measure_width(trial, font) <= max_w:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                if _measure_width(word, font) > max_w:
                    tmp = ""
                    for ch in word:
                        if _measure_width(tmp + ch, font) <= max_w:
                            tmp += ch
                        else:
                            if tmp:
                                lines.append(tmp)
                            tmp = ch
                    cur = tmp
                else:
                    cur = word
        if cur:
            lines.append(cur)
        natural = lines or [text]

    if min_lines > 1 and len(natural) < min_lines:
        forced = _force_split(text, min_lines)
        # Only use forced split if every line fits in max_w
        if all(_measure_width(ln, font) <= max_w for ln in forced):
            return forced

    return natural


def render(image_bgr: np.ndarray, items: list[RenderItem]) -> np.ndarray:
    img_h, img_w = image_bgr.shape[:2]
    pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    for item in items:
        if not item.text.strip():
            continue

        x1, y1, x2, y2 = _aabb(item.bbox)
        box_w = max(x2 - x1, 1)
        box_h = max(y2 - y1, 1)
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        _, text_color = block_bg_and_text_color(item.src_color_region)

        # Number of source lines to target for layout.
        # For CJK output each character packs ~3× the information of a Latin letter,
        # so the translation is always shorter than the source.  Forcing min_lines
        # equal to the source line count produces many thin, tiny-font lines.
        # Cap it at ⌈source_line_count/3⌉ for CJK; keep full count for Latin.
        if _is_cjk(item.text):
            min_lines = max(1, (item.source_line_count + 2) // 3)
        else:
            min_lines = max(1, item.source_line_count)

        font_size = max(int(box_h * 0.9), 12)

        # For forced multi-line: lower min_size so the loop can reach a font
        # where min_lines * line_h * 1.1 <= box_h.
        # NotoSansTC reports line_h (ascent+descent) ≈ font_size × 1.45,
        # so the real minimum satisfying the constraint is:
        #   font_size ≤ box_h / (min_lines × 1.45 × 1.1) ≈ box_h / (min_lines × 1.6)
        # Use divisor 1.8 to give a comfortable margin below that boundary.
        if min_lines > 1:
            min_size = max(6, int(box_h / (min_lines * 1.8)))
        else:
            min_size = max(10, int(box_h * 0.3))

        font_path = NOTO_TC if os.path.exists(NOTO_TC) else None

        best_font  = None
        best_lines: list[str] = [item.text]

        while font_size >= min_size:
            try:
                font = (
                    ImageFont.truetype(font_path, font_size)
                    if font_path
                    else ImageFont.load_default()
                )
            except Exception:
                font = ImageFont.load_default()
                best_font  = font
                best_lines = [item.text]
                break

            try:
                ascent, descent = font.getmetrics()
                line_h = ascent + descent
            except Exception:
                line_h = font_size

            lines   = _wrap_text(item.text, font, box_w, min_lines=min_lines)
            total_h = len(lines) * line_h * 1.1
            max_w   = max(_measure_width(line, font) for line in lines)

            if max_w <= box_w and total_h <= box_h:
                best_font  = font
                best_lines = lines
                break

            best_font  = font
            best_lines = lines
            font_size -= 2

        if best_font is None:
            continue

        # Stroke / outline for legibility — use pixel-mean bg (same as before Patch A)
        # so that the contrast threshold behaves identically to the pre-patch baseline.
        use_stroke   = False
        stroke_color = None
        if item.src_color_region is not None and item.src_color_region.size > 0:
            mean_bg  = cv2.cvtColor(item.src_color_region, cv2.COLOR_BGR2RGB).mean(axis=(0, 1))
            tc       = np.array(text_color, dtype=float)
            bg       = np.array(mean_bg, dtype=float)
            contrast = np.abs(tc - bg).mean()
            if contrast < 60:
                use_stroke   = True
                lum          = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
                stroke_color = (0, 0, 0) if lum > 128 else (255, 255, 255)

        # Shadow for large hero titles
        is_hero       = box_h > img_h * 0.05
        shadow_offset = max(1, font_size // 20) if is_hero else 0

        try:
            ascent, descent = best_font.getmetrics()
            line_h = float(ascent + descent)
        except Exception:
            line_h = float(font_size)

        total_h = len(best_lines) * line_h * 1.1

        # Anchor text block at the bbox center (same position as original text).
        # Clamp so the block never starts above y1 — this is the hard constraint
        # requested by the user: rendered text must not exceed the merged bbox.
        draw_y = max(float(y1), cy - total_h / 2)

        for line in best_lines:
            # Stop drawing if the next line would overflow the bbox bottom
            if draw_y + line_h > float(y2) + 2:
                break

            line_w = _measure_width(line, best_font)
            draw_x = cx - line_w / 2

            if shadow_offset > 0:
                shadow_c = (0, 0, 0) if sum(text_color) > 384 else (80, 80, 80)
                draw.text(
                    (draw_x + shadow_offset, draw_y + shadow_offset),
                    line, font=best_font, fill=shadow_c,
                )

            if use_stroke and stroke_color:
                draw.text(
                    (draw_x, draw_y), line, font=best_font,
                    fill=text_color, stroke_width=1, stroke_fill=stroke_color,
                )
            else:
                draw.text((draw_x, draw_y), line, font=best_font, fill=text_color)

            draw_y += line_h * 1.1

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
