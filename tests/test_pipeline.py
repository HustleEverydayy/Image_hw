"""Integration test: mock translator, run full pipeline, verify PNG output."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import cv2
import pytest
from unittest.mock import patch, MagicMock


SAMPLE = os.path.join(os.path.dirname(__file__), "..", "samples", "psychologies_fr.jpg")


@pytest.mark.skipif(not os.path.exists(SAMPLE), reason="Sample image not present")
def test_pipeline_returns_png():
    """Full pipeline with a mocked translator should return a valid PNG."""
    from app.pipeline import translate_image

    mock_translator = MagicMock()
    mock_translator.translate.return_value = "測試翻譯文字"

    with patch("app.pipeline._get_translator", return_value=mock_translator):
        with open(SAMPLE, "rb") as f:
            data = f.read()
        result = translate_image(data, "zh-TW", None)

    # Should be valid PNG bytes
    assert result[:4] == b"\x89PNG", "Output is not a PNG file"
    arr = np.frombuffer(result, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None and img.shape[0] > 0


def test_pipeline_empty_bytes_raises():
    from app.pipeline import translate_image
    with pytest.raises(Exception):
        translate_image(b"not an image", "zh-TW", None)
