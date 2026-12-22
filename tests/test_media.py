from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from helios import media


def _solid(width: int, height: int, color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", (width, height), color)


def test_encode_png_base64_roundtrip():
    image = Image.new("RGB", (7, 5), (12, 34, 56))
    image.putpixel((3, 2), (200, 100, 50))
    raw = base64.b64decode(media.encode_png_base64(image))
    assert raw.startswith(b"\x89PNG")
    decoded = Image.open(io.BytesIO(raw))
    assert decoded.size == (7, 5)
    assert decoded.convert("RGB").getpixel((3, 2)) == (200, 100, 50)


def test_blank_image():
    blank = media.blank_image()
    assert blank.size == (64, 64)
    assert blank.mode == "RGB"
    assert blank.getpixel((0, 0)) == (255, 255, 255)
    assert media.blank_image(16).size == (16, 16)


def test_contact_sheet_default_layout_for_six_frames():
    frames = [_solid(448, 256, (10 * i, 20, 30)) for i in range(6)]
    labels = [f"Frame {i}" for i in range(6)]
    sheet = media.contact_sheet(frames, labels)
    pad, bar, width, height = 8, 26, 448, 256
    assert sheet.size == (3 * width + 4 * pad, 2 * (height + bar) + 3 * pad)
    for index, frame in enumerate(frames):
        row, col = divmod(index, 3)
        x = pad + col * (width + pad)
        y = pad + row * (height + bar + pad)
        assert sheet.getpixel((x + 2, y + 2)) == media.LABEL_BACKGROUND
        assert sheet.getpixel((x + width // 2, y + bar + height // 2)) == frame.getpixel((0, 0))
    assert sheet.getpixel((0, 0)) == media.SHEET_BACKGROUND


def test_contact_sheet_columns_for_small_sets_and_custom_cols():
    three = media.contact_sheet([_solid(10, 4, (1, 2, 3)) for _ in range(3)], None)
    assert three.size == (3 * 10 + 4 * 8, 4 + 2 * 8)
    two = media.contact_sheet([_solid(10, 4, (1, 2, 3)) for _ in range(2)], None)
    assert two.size == (2 * 10 + 3 * 8, 4 + 2 * 8)
    four = media.contact_sheet([_solid(10, 4, (1, 2, 3)) for _ in range(4)], None)
    assert four.size == (2 * 10 + 3 * 8, 2 * 4 + 3 * 8)
    stacked = media.contact_sheet([_solid(10, 4, (1, 2, 3)) for _ in range(2)], ["a", "b"], cols=1)
    assert stacked.size == (10 + 2 * 8, 2 * (4 + 26) + 3 * 8)


def test_contact_sheet_converts_frame_modes():
    frame = Image.new("L", (4, 4), 128)
    sheet = media.contact_sheet([frame], None)
    assert sheet.mode == "RGB"
    assert sheet.getpixel((8, 8)) == (128, 128, 128)


def test_contact_sheet_rejects_bad_input():
    frame = _solid(4, 4, (0, 0, 0))
    with pytest.raises(ValueError, match="at least one frame"):
        media.contact_sheet([], None)
    with pytest.raises(ValueError, match="labels"):
        media.contact_sheet([frame, frame], ["only one"])
    with pytest.raises(ValueError, match="cols"):
        media.contact_sheet([frame], None, cols=0)
