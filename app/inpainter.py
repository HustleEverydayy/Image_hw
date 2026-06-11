import cv2
import numpy as np
from app.schemas import Bbox


def remove_text(
    image: np.ndarray,
    bboxes: list[Bbox],
    debug_mask_path: str | None = None,
) -> np.ndarray:
    if not bboxes:
        return image.copy()

    img_h, img_w = image.shape[:2]
    img_area = img_h * img_w

    large_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    small_mask = np.zeros((img_h, img_w), dtype=np.uint8)

    for bb in bboxes:
        pts = np.array(bb, dtype=np.int32)
        xs, ys = pts[:, 0], pts[:, 1]
        box_h = int(ys.max() - ys.min())
        box_area = int((xs.max() - xs.min()) * box_h)

        # Larger dilation = cleaner ghost-edge removal
        dilate_px = max(8, int(box_h * 0.25))

        tmp = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.fillPoly(tmp, [pts], 255)
        kernel = np.ones((dilate_px, dilate_px), np.uint8)
        tmp = cv2.dilate(tmp, kernel, iterations=1)

        if box_area > img_area * 0.05:
            large_mask = cv2.bitwise_or(large_mask, tmp)
        else:
            small_mask = cv2.bitwise_or(small_mask, tmp)

    if debug_mask_path:
        vis = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        vis[large_mask > 0] = (0, 0, 255)   # red = NS
        vis[small_mask > 0] = (0, 255, 0)   # green = TELEA
        cv2.imwrite(debug_mask_path, vis)

    result = image.copy()

    # Large blocks: NS inpaint then medianBlur inside mask to remove edge halos
    if large_mask.any():
        inpainted = cv2.inpaint(result, large_mask, 5, cv2.INPAINT_NS)
        blurred   = cv2.medianBlur(inpainted, 5)
        mask3     = large_mask[:, :, np.newaxis] > 0
        result    = np.where(mask3, blurred, inpainted)

    # Small blocks: TELEA (better for thin strokes)
    if small_mask.any():
        result = cv2.inpaint(result, small_mask, 7, cv2.INPAINT_TELEA)

    return result
