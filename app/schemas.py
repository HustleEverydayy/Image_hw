from dataclasses import dataclass, field
from typing import Optional


@dataclass
class OcrBlock:
    text: str
    bbox: list[tuple[int, int]]  # 4 corner points, clockwise from top-left
    confidence: float
    source_line_count: int = 1  # number of OCR lines merged into this block


@dataclass
class RenderItem:
    text: str
    bbox: list[tuple[int, int]]
    src_color_region: "Optional[object]" = field(default=None)  # np.ndarray crop
    source_line_count: int = 1


Bbox = list[tuple[int, int]]
