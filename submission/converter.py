"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Quy ước được suy ra từ kết quả đo thực tế trong convention_probe.json trên Qwen3-VL-4B.
"""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order)
INFERRED_SCALE = "norm1000"
INFERRED_ORDER = "xyxy"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if INFERRED_SCALE not in ("norm1000", "relative01", "absolute_pixels"):
        raise ValueError(
            f"INFERRED_SCALE chưa được thiết lập từ convention_probe.json: {INFERRED_SCALE!r}"
        )
    if INFERRED_ORDER not in ("xyxy", "yxyx"):
        raise ValueError(
            f"INFERRED_ORDER chưa được thiết lập từ convention_probe.json: {INFERRED_ORDER!r}"
        )
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        raise ValueError("raw_box phải gồm đúng 4 số")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_box):
        raise ValueError("Các phần tử của raw_box phải là số")

    a, b, c, d = map(float, raw_box)
    if INFERRED_ORDER == "xyxy":
        x1, y1, x2, y2 = a, b, c, d
    else:
        y1, x1, y2, x2 = a, b, c, d

    if INFERRED_SCALE == "relative01":
        x1, y1, x2, y2 = x1 * 1000.0, y1 * 1000.0, x2 * 1000.0, y2 * 1000.0
    elif INFERRED_SCALE == "absolute_pixels":
        if not img_w or not img_h or img_w <= 0 or img_h <= 0:
            raise ValueError(f"Kích thước ảnh không hợp lệ: ({img_w}, {img_h})")
        x1, x2 = x1 * 1000.0 / img_w, x2 * 1000.0 / img_w
        y1, y2 = y1 * 1000.0 / img_h, y2 * 1000.0 / img_h

    xmin, xmax = sorted((x1, x2))
    ymin, ymax = sorted((y1, y2))
    return [
        round(max(0.0, min(1000.0, xmin)), 1),
        round(max(0.0, min(1000.0, ymin)), 1),
        round(max(0.0, min(1000.0, xmax)), 1),
        round(max(0.0, min(1000.0, ymax)), 1),
    ]
