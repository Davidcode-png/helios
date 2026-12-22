"""Image helpers for hosted single-image VLM calls: PNG encoding and labelled contact sheets."""

from __future__ import annotations

import base64
import io
import math
from collections.abc import Sequence

from PIL import Image, ImageDraw, ImageFont

BLANK_SIZE = 64
SHEET_BACKGROUND = (255, 255, 255)
LABEL_BACKGROUND = (24, 24, 28)
LABEL_FOREGROUND = (255, 255, 255)


def encode_png_base64(image: Image.Image) -> str:
    """PNG-encode ``image`` and return plain base64 (no data-URL prefix)."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def blank_image(size: int = BLANK_SIZE) -> Image.Image:
    """Plain white image used for text-only calls, since the hosted endpoint requires an image."""
    return Image.new("RGB", (size, size), (255, 255, 255))


def contact_sheet(
    frames: Sequence[Image.Image],
    labels: Sequence[str] | None = None,
    *,
    cols: int | None = None,
    label_height: int = 26,
    pad: int = 8,
    label_font_size: int = 18,
) -> Image.Image:
    """Lay frames out in a labelled grid (reading order) so one image can show several frames.

    Up to three frames go in one row; more use a near-square grid unless ``cols`` is given.
    """
    if not frames:
        raise ValueError("contact_sheet needs at least one frame")
    if labels is not None and len(labels) != len(frames):
        raise ValueError("labels must match frames in length")
    count = len(frames)
    if cols is None:
        cols = count if count <= 3 else math.ceil(math.sqrt(count))
    if cols < 1:
        raise ValueError(f"cols must be >= 1, got {cols}")
    rows = math.ceil(count / cols)
    width, height = frames[0].size
    bar = label_height if labels is not None else 0
    sheet = Image.new(
        "RGB",
        (cols * width + (cols + 1) * pad, rows * (height + bar) + (rows + 1) * pad),
        SHEET_BACKGROUND,
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=label_font_size) if labels is not None else None
    for index, frame in enumerate(frames):
        row, col = divmod(index, cols)
        x = pad + col * (width + pad)
        y = pad + row * (height + bar + pad)
        if labels is not None:
            draw.rectangle([x, y, x + width - 1, y + bar - 1], fill=LABEL_BACKGROUND)
            assert font is not None
            draw.text(
                (x + 8, y + (bar - label_font_size) // 2 - 1),
                labels[index],
                fill=LABEL_FOREGROUND,
                font=font,
            )
        sheet.paste(frame.convert("RGB"), (x, y + bar))
    return sheet
