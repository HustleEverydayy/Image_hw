import math
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

from app.schemas import RenderItem

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "fonts")
NOTO_TC = os.path.join(ASSETS_DIR, "NotoSansTC-Regular.otf")
FALLBACK_FONT = NOTO_TC

# Layout constants — font-independent design choices, not font-specific measurements.
LINE_SPACING = 1.15   # multiplier on measured (ascent+descent) for inter-line gap
MIN_FONT_SIZE = 10    # absolute floor to prevent unreadably tiny text


def _aabb(bbox: list[tuple[int, int]]) -> tuple[int, int, int, int]:
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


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


def _latin_wrap(
    text: str,
    font: ImageFont.FreeTypeFont,
    box_w: int,
    draw: ImageDraw.ImageDraw,
) -> list[str]:
    """Word-based wrap for Latin text; char-wise fallback for over-long single words."""
    words = text.split()
    lines, cur = [], ""
    for word in words:
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=font) <= box_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            if draw.textlength(word, font=font) > box_w:
                tmp = ""
                for ch in word:
                    if draw.textlength(tmp + ch, font=font) <= box_w:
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
    return lines or [text]


def balanced_wrap(
    text: str,
    font: ImageFont.FreeTypeFont,
    box_w: int,
    draw: ImageDraw.ImageDraw,
) -> list[str]:
    """Balanced CJK wrap: fewest lines possible, characters evenly distributed.

    Computes the minimum number of lines needed at the current font size by
    measuring the full rendered width, then evenly slices characters across
    that many lines.  Avoids greedy splits that break logical word units
    (e.g. 情/感 split across lines by a fill-first algorithm).
    """
    full_w = draw.textlength(text, font=font)
    n_lines = max(1, math.ceil(full_w / box_w)) if box_w > 0 else 1
    while True:
        per = math.ceil(len(text) / n_lines)
        lines = [text[i : i + per] for i in range(0, len(text), per)]
        if all(draw.textlength(ln, font=font) <= box_w for ln in lines):
            return lines
        n_lines += 1
        if n_lines > len(text):
            return list(text)


def fit_font(
    lines_fn,
    font_path: str,
    box_w: int,
    box_h: int,
    draw: ImageDraw.ImageDraw,
) -> tuple[int, list[str]]:
    """Binary-search for the largest font where all wrapped lines fit the box.

    Uses font.getmetrics() for the actual measured line height — no font-specific
    magic divisors.  Works correctly with any TTF/OTF file.

    lines_fn(font) -> list[str]: returns the text layout for a given font.
    """
    hi = max(MIN_FONT_SIZE, int(box_h * 1.1))
    lo = MIN_FONT_SIZE
    best_size = MIN_FONT_SIZE
    try:
        best_lines: list[str] = lines_fn(ImageFont.truetype(font_path, MIN_FONT_SIZE))
    except Exception:
        return MIN_FONT_SIZE, [""]

    while lo <= hi:
        mid = (lo + hi) // 2
        try:
            font = ImageFont.truetype(font_path, mid)
        except Exception:
            hi = mid - 1
            continue
        lines = lines_fn(font)
        ascent, descent = font.getmetrics()
        line_h = (ascent + descent) * LINE_SPACING
        total_h = line_h * len(lines)
        max_w = max((draw.textlength(ln, font=font) for ln in lines), default=0)
        if total_h <= box_h and max_w <= box_w:
            best_size, best_lines = mid, lines
            lo = mid + 1
        else:
            hi = mid - 1

    return best_size, best_lines


def render(image_bgr: np.ndarray, items: list[RenderItem]) -> np.ndarray:
    img_h, img_w = image_bgr.shape[:2]
    pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    font_path = NOTO_TC if os.path.exists(NOTO_TC) else None

    for item in items:
        if not item.text.strip():
            continue

        x1, y1, x2, y2 = _aabb(item.bbox)
        box_w = max(x2 - x1, 1)
        box_h = max(y2 - y1, 1)
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        _, text_color = block_bg_and_text_color(item.src_color_region)

        if font_path:
            if _is_cjk(item.text):
                lines_fn = lambda f, t=item.text, bw=box_w: balanced_wrap(t, f, bw, draw)
            else:
                lines_fn = lambda f, t=item.text, bw=box_w: _latin_wrap(t, f, bw, draw)
            font_size, best_lines = fit_font(lines_fn, font_path, box_w, box_h, draw)
            try:
                best_font = ImageFont.truetype(font_path, font_size)
            except Exception:
                best_font = ImageFont.load_default()
                best_lines = [item.text]
                font_size = MIN_FONT_SIZE
        else:
            best_font = ImageFont.load_default()
            best_lines = [item.text]
            font_size = MIN_FONT_SIZE

        # Stroke / outline — pixel-mean bg keeps contrast logic stable across blocks.
        use_stroke = False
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

        is_hero       = box_h > img_h * 0.05
        shadow_offset = max(1, font_size // 20) if is_hero else 0

        ascent, descent = best_font.getmetrics()
        line_h  = float((ascent + descent) * LINE_SPACING)
        total_h = len(best_lines) * line_h

        # Anchor text block at the bbox center; clamp so block never starts above y1.
        draw_y = max(float(y1), cy - total_h / 2)

        for line in best_lines:
            if draw_y + line_h > float(y2) + 2:
                break

            line_w = draw.textlength(line, font=best_font)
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

            draw_y += line_h

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
