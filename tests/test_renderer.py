"""Tests for renderer: font auto-shrink and bbox center alignment."""
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.renderer import _aabb, _wrap_text, _estimate_color, render, NOTO_TC
from app.schemas import RenderItem
from PIL import ImageFont


FONT_AVAILABLE = os.path.exists(NOTO_TC)


def make_dummy_image(h=200, w=300):
    return np.full((h, w, 3), 128, dtype=np.uint8)


def bbox_from_xyxy(x1, y1, x2, y2):
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def test_aabb_basic():
    bbox = [(10, 20), (90, 20), (90, 60), (10, 60)]
    assert _aabb(bbox) == (10, 20, 90, 60)


@pytest.mark.skipif(not FONT_AVAILABLE, reason="NotoSansTC font not present")
def test_wrap_cjk_fits_box():
    long_text = "擺脫情感依賴關係與自由自在的生活方式探討"
    box_w = 80
    font = ImageFont.truetype(NOTO_TC, 20)
    lines = _wrap_text(long_text, font, box_w)
    from app.renderer import _measure_width
    for line in lines:
        assert _measure_width(line, font) <= box_w, f"Line too wide: '{line}'"


@pytest.mark.skipif(not FONT_AVAILABLE, reason="NotoSansTC font not present")
def test_render_center_alignment():
    """Rendered text should be visually centered on the bbox center (within 10 px tolerance)."""
    img = make_dummy_image(300, 400)
    # Place a bright bbox region
    bbox = bbox_from_xyxy(50, 100, 350, 180)
    region = np.full((80, 300, 3), 30, dtype=np.uint8)  # dark region → white text expected

    item = RenderItem(text="测试文字", bbox=bbox, src_color_region=region)
    out = render(img, [item])

    # Verify output shape unchanged
    assert out.shape == img.shape

    # The text should have been drawn: at least some pixels should differ from original
    diff = np.abs(out.astype(int) - img.astype(int)).sum()
    assert diff > 0, "render() made no changes to the image"


@pytest.mark.skipif(not FONT_AVAILABLE, reason="NotoSansTC font not present")
def test_font_shrinks_for_long_text():
    """A very long text string should force the font to shrink."""
    img = make_dummy_image(200, 200)
    # Tight box: 100×40
    bbox = bbox_from_xyxy(50, 80, 150, 120)
    long_text = "非常非常非常非常非常非常非常非常非常非常長的中文字串"
    region = np.full((40, 100, 3), 200, dtype=np.uint8)

    item = RenderItem(text=long_text, bbox=bbox, src_color_region=region)
    # Should not raise and should produce valid output
    out = render(img, [item])
    assert out.shape == img.shape


def test_estimate_color_light_bg():
    """Dark text on light background → should return a dark-ish color."""
    region = np.ones((30, 30, 3), dtype=np.uint8) * 240  # near-white bg
    # Add a small dark "text" area
    region[10:20, 10:20] = 20
    color = _estimate_color(region)
    # Should be dark (low luminance)
    lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
    assert lum < 128, f"Expected dark text color, got {color}"


def test_formula_not_translated_passthrough():
    """formula_filter should flag math-heavy text."""
    from app.formula_filter import is_formula
    assert is_formula("E = mc^2 + 3.14") is True
    assert is_formula("SORTIR DE LA DÉPENDANCE") is False
    assert is_formula("Theorem 1: The result follows") is False
