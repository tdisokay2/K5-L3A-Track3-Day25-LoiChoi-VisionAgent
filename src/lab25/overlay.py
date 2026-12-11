"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    xmin, ymin, xmax, ymax = box
    return [
        round(xmin * img_w / 1000),
        round(ymin * img_h / 1000),
        round(xmax * img_w / 1000),
        round(ymax * img_h / 1000),
    ]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    image_path = Path(image_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    draw = ImageDraw.Draw(image)
    img_w, img_h = image.size
    line_width = max(3, round(min(img_w, img_h) * 0.006))
    font = ImageFont.load_default()

    for box, color, label in (
        (gold_box, GOLD_COLOR, "GOLD"),
        (pred_box, PRED_COLOR, "PRED"),
    ):
        if box is None:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, img_w, img_h)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)

        label_bounds = draw.textbbox((0, 0), label, font=font)
        label_w = label_bounds[2] - label_bounds[0]
        label_h = label_bounds[3] - label_bounds[1]
        label_x = min(max(x1, 0), max(0, img_w - label_w - 4))
        label_y = y1 - label_h - 4
        if label_y < 0:
            label_y = min(y1 + line_width + 1, max(0, img_h - label_h - 4))
        draw.rectangle(
            (label_x, label_y, label_x + label_w + 4, label_y + label_h + 4),
            fill=color,
        )
        draw.text((label_x + 2, label_y + 2), label, fill=(255, 255, 255), font=font)

    if caption:
        caption_bounds = draw.multiline_textbbox((0, 0), caption, font=font)
        caption_w = caption_bounds[2] - caption_bounds[0]
        caption_h = caption_bounds[3] - caption_bounds[1]
        draw.rectangle((0, 0, min(img_w, caption_w + 8), min(img_h, caption_h + 8)), fill=(0, 0, 0))
        draw.multiline_text((4, 4), caption, fill=(255, 255, 255), font=font)

    image.save(out_path, format="PNG")
    return out_path
