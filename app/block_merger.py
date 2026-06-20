import logging
import statistics
import numpy as np
from app.schemas import OcrBlock
from app.ocr import bbox_to_xyxy

logger = logging.getLogger(__name__)

X_OVERLAP_MIN    = 0.30
V_GAP_RATIO_MAX  = 1.20
HEIGHT_RATIO_MAX = 1.40

# Horizontal (same-line) merge parameters.
H_MERGE_GAP_RATIO = 1.2   # gap between right edge of A and left edge of B < avg_h × this
H_Y_CENTER_RATIO  = 0.50  # y-center difference < avg_h × this → same row
H_COLOR_THRESH    = 50    # BGR L2 distance; blocks must share similar dominant colour

# Post-filter: reject merged groups that look like accidental over-merges.
# 50% chosen so the big SORTIR DE / LA DÉPENDANCE / AFFECTIVE title (~42% tall)
# still passes, while the left-column 8-block monster (~53%) is rejected.
MAX_MERGED_HEIGHT_RATIO = 0.35   # reject if merged group > 35% of image height
MAX_FONT_SIZE_CV        = 0.25   # reject if font-size CV > 25%
MAX_GROUP_MEMBERS       = 5      # reject if more than 5 blocks merged (prevents
                                 # transitivity from merging unrelated columns)


def _x_overlap_ratio(a: tuple, b: tuple) -> float:
    ax1, _, ax2, _ = a
    bx1, _, bx2, _ = b
    overlap = max(0, min(ax2, bx2) - max(ax1, bx1))
    narrower = min(ax2 - ax1, bx2 - bx1)
    return 0.0 if narrower == 0 else overlap / narrower


def _v_gap(a: tuple, b: tuple) -> float:
    """Vertical gap in pixels between the two boxes (0 if they overlap/touch)."""
    _, ay1, _, ay2 = a
    _, by1, _, by2 = b
    if ay1 > by1:
        ay1, ay2, by1, by2 = by1, by2, ay1, ay2
    return max(0.0, float(by1 - ay2))


def _avg_height(a: tuple, b: tuple) -> float:
    _, ay1, _, ay2 = a
    _, by1, _, by2 = b
    return ((ay2 - ay1) + (by2 - by1)) / 2.0


def _dom_color(img: np.ndarray, xyxy: tuple) -> tuple[int, int, int]:
    """Most-common 16-unit quantised BGR bucket of a crop."""
    x1, y1, x2, y2 = xyxy
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return (128, 128, 128)
    px = (img[y1:y2, x1:x2].reshape(-1, 3).astype(np.int32) // 16) * 16
    colors, counts = np.unique(px, axis=0, return_counts=True)
    d = colors[int(np.argmax(counts))]
    return int(d[0]), int(d[1]), int(d[2])


def _merge_horizontal(
    blocks: list[OcrBlock],
    img: "np.ndarray | None" = None,
) -> list[OcrBlock]:
    """Merge blocks that sit on the same visual line with a small horizontal gap.

    Runs AFTER the vertical merge so multi-line titles are already consolidated.
    Only merges left-to-right neighbours that are close in y-centre, similar in
    height, within H_MERGE_GAP_RATIO × avg_height horizontally, and (when an
    image is supplied) share a similar dominant colour.
    """
    if len(blocks) <= 1:
        return blocks

    xyxys = [bbox_to_xyxy(b.bbox) for b in blocks]
    n = len(blocks)
    colors: list = [_dom_color(img, xy) for xy in xyxys] if img is not None else [None] * n

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        parent[find(x)] = find(y)

    merge_log: list[str] = []
    # Process pairs in left-to-right order
    order = sorted(range(n), key=lambda i: xyxys[i][0])

    for ii in range(len(order)):
        for jj in range(ii + 1, len(order)):
            i, j = order[ii], order[jj]
            ai, aj = xyxys[i], xyxys[j]

            # j must be to the right and not overlapping i
            gap = aj[0] - ai[2]
            if gap < 0:
                continue

            hi = ai[3] - ai[1]
            hj = aj[3] - aj[1]
            if hi == 0 or hj == 0:
                continue
            avg_h = (hi + hj) / 2.0

            if gap >= avg_h * H_MERGE_GAP_RATIO:
                continue  # too far apart

            cy_i = (ai[1] + ai[3]) / 2.0
            cy_j = (aj[1] + aj[3]) / 2.0
            if abs(cy_i - cy_j) > avg_h * H_Y_CENTER_RATIO:
                continue  # different rows

            if (hi / hj if hi > hj else hj / hi) > HEIGHT_RATIO_MAX:
                continue  # very different font sizes

            if colors[i] is not None and colors[j] is not None:
                dist = float(np.linalg.norm(np.array(colors[i]) - np.array(colors[j])))
                if dist >= H_COLOR_THRESH:
                    continue  # different dominant colours → different visual regions

            if find(i) != find(j):
                merge_log.append(
                    f"  H-MERGE #{i} {blocks[i].text!r:.25s} ↔"
                    f" #{j} {blocks[j].text!r:.25s}"
                    f"  (gap={gap:.0f}px avg_h={avg_h:.0f}px)"
                )
                union(i, j)

    if merge_log:
        logger.info("block_merger horizontal merges:\n%s", "\n".join(merge_log))

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    result: list[OcrBlock] = []
    for indices in groups.values():
        if len(indices) == 1:
            result.append(blocks[indices[0]])
            continue
        indices_sorted = sorted(indices, key=lambda i: xyxys[i][0])  # left to right
        all_pts = [pt for i in indices_sorted for pt in blocks[i].bbox]
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        text = " ".join(blocks[i].text for i in indices_sorted)
        conf = max(blocks[i].confidence for i in indices_sorted)
        src_lines = max(getattr(blocks[i], "source_line_count", 1) for i in indices_sorted)
        result.append(OcrBlock(
            text=text,
            bbox=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
            confidence=conf,
            source_line_count=src_lines,
        ))

    logger.info("block_merger horizontal: %d → %d blocks", n, len(result))
    return result


def merge(blocks: list[OcrBlock], img_h: int = 0, img: "np.ndarray | None" = None) -> list[OcrBlock]:
    if not blocks:
        return blocks

    xyxys = [bbox_to_xyxy(b.bbox) for b in blocks]
    n = len(blocks)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        parent[find(x)] = find(y)

    merge_log: list[str] = []

    for i in range(n):
        for j in range(i + 1, n):
            a, b = xyxys[i], xyxys[j]
            if _x_overlap_ratio(a, b) < X_OVERLAP_MIN:
                continue
            avg_h = _avg_height(a, b)
            if avg_h == 0:
                continue
            if _v_gap(a, b) > V_GAP_RATIO_MAX * avg_h:
                continue
            ha, hb = a[3] - a[1], b[3] - b[1]
            if ha == 0 or hb == 0:
                continue
            if (ha / hb if ha > hb else hb / ha) > HEIGHT_RATIO_MAX:
                continue
            if find(i) != find(j):
                merge_log.append(
                    f"  MERGE #{i} {blocks[i].text!r:.25s} ↔"
                    f" #{j} {blocks[j].text!r:.25s}"
                    f"  (ovlp={_x_overlap_ratio(a,b):.2f}"
                    f" gap={_v_gap(a,b):.0f}px"
                    f" avg_h={avg_h:.0f}px)"
                )
                union(i, j)

    if merge_log:
        logger.info("block_merger candidate merges:\n%s", "\n".join(merge_log))
    else:
        logger.info("block_merger: no candidates")

    # ---- Assemble groups with post-filter --------------------------------
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    reject_log: list[str] = []
    merged: list[OcrBlock] = []

    for indices in groups.values():
        indices_sorted = sorted(indices, key=lambda i: xyxys[i][1])

        # Single-member group: no merge check needed
        if len(indices_sorted) == 1:
            merged.append(blocks[indices_sorted[0]])
            continue

        # Compute merged bbox
        all_pts = [pt for i in indices_sorted for pt in blocks[i].bbox]
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        merged_h = y2 - y1

        reject_reason: str | None = None

        # Check 1: too many members — prevents column-spanning over-merges
        if len(indices_sorted) > MAX_GROUP_MEMBERS:
            reject_reason = (
                f"member count {len(indices_sorted)} > {MAX_GROUP_MEMBERS}"
            )

        # Check 2: merged group too tall
        if reject_reason is None and img_h > 0 and merged_h > img_h * MAX_MERGED_HEIGHT_RATIO:
            reject_reason = (
                f"height {merged_h}px > {img_h * MAX_MERGED_HEIGHT_RATIO:.0f}px"
                f" ({MAX_MERGED_HEIGHT_RATIO*100:.0f}% of {img_h}px image)"
            )

        # Check 3: font-size variation too high (mixed large headline + small body)
        if reject_reason is None and len(indices_sorted) >= 2:
            heights = [xyxys[i][3] - xyxys[i][1] for i in indices_sorted]
            mean_h = sum(heights) / len(heights)
            if mean_h > 0:
                std_h = statistics.stdev(heights)
                cv = std_h / mean_h
                if cv > MAX_FONT_SIZE_CV:
                    reject_reason = (
                        f"font-size CV {cv:.2f} > {MAX_FONT_SIZE_CV}"
                        f" (heights={[round(h) for h in heights]})"
                    )

        if reject_reason:
            member_texts = [blocks[i].text[:20] for i in indices_sorted]
            reject_log.append(
                f"  REJECT [{', '.join(repr(t) for t in member_texts)}]: {reject_reason}"
            )
            # Revert: keep each block individually
            for i in indices_sorted:
                merged.append(blocks[i])
        else:
            text = " ".join(blocks[i].text for i in indices_sorted)
            union_bbox = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            conf = max(blocks[i].confidence for i in indices_sorted)
            merged.append(OcrBlock(text=text, bbox=union_bbox, confidence=conf,
                                   source_line_count=len(indices_sorted)))

    if reject_log:
        logger.info("block_merger post-filter rejections:\n%s", "\n".join(reject_log))

    logger.info("block_merger: %d raw → %d merged blocks", n, len(merged))

    # Second pass: merge same-line horizontal neighbours (e.g. "COUPLE, FAMILLE, AMIS").
    merged = _merge_horizontal(merged, img=img)
    return merged
