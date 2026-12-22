"""Deterministic synthetic frames, chat messages, and smoke-test cases."""

from __future__ import annotations

import base64
import io
from collections.abc import Sequence
from functools import cache
from typing import Any

from PIL import Image, ImageDraw

from helios.bench import SmokeCase

FRAME_W, FRAME_H = 448, 256


def _blank_frame() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (FRAME_W, FRAME_H), (236, 238, 242))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 196, FRAME_W, FRAME_H], fill=(204, 206, 212))
    return img, draw


def _draw_person(
    draw: ImageDraw.ImageDraw, x: int, *, right_arm: str = "down", leg_split: int = 0
) -> None:
    """Stick figure. right_arm: 'down' | 'reaching' | 'holding' | 'carrying'."""
    shirt = (44, 70, 170)
    draw.ellipse([x - 14, 62, x + 14, 90], fill=(232, 190, 150), outline=(60, 50, 40), width=2)
    draw.rounded_rectangle([x - 13, 90, x + 13, 152], radius=5, fill=shirt)
    draw.line([x - 6, 152, x - 8 - leg_split, 198], fill=(34, 44, 110), width=7)
    draw.line([x + 6, 152, x + 8 + leg_split, 198], fill=(34, 44, 110), width=7)
    draw.line([x - 13, 100, x - 26, 140], fill=shirt, width=6)
    if right_arm == "down":
        draw.line([x + 13, 100, x + 26, 140], fill=shirt, width=6)
    elif right_arm == "reaching":
        draw.line([x + 13, 100, x + 58, 172], fill=shirt, width=6)
    elif right_arm == "holding":
        draw.line([x + 13, 100, x + 44, 128], fill=shirt, width=6)
    elif right_arm == "carrying":
        draw.line([x + 13, 100, x + 24, 140], fill=shirt, width=6)


def _draw_bag(draw: ImageDraw.ImageDraw, left: int, top: int) -> None:
    draw.rounded_rectangle(
        [left, top, left + 46, top + 40],
        radius=6,
        fill=(139, 94, 52),
        outline=(84, 54, 28),
        width=3,
    )
    draw.arc(
        [left + 10, top - 14, left + 36, top + 10],
        start=180,
        end=360,
        fill=(84, 54, 28),
        width=4,
    )


def pickup_scene() -> list[Image.Image]:
    """Six frames: a person walks to a bag, reaches down, lifts it in frame 4, and carries it away."""
    frames: list[Image.Image] = []
    for i in range(6):
        img, draw = _blank_frame()
        if i == 0:
            _draw_person(draw, 90)
            _draw_bag(draw, 330, 180)
        elif i == 1:
            _draw_person(draw, 190, leg_split=6)
            _draw_bag(draw, 330, 180)
        elif i == 2:
            _draw_person(draw, 286)
            _draw_bag(draw, 330, 180)
        elif i == 3:
            _draw_person(draw, 286, right_arm="reaching")
            _draw_bag(draw, 330, 180)
        elif i == 4:
            _draw_person(draw, 286, right_arm="holding")
            _draw_bag(draw, 318, 92)
        else:
            _draw_person(draw, 196, right_arm="carrying", leg_split=6)
            _draw_bag(draw, 222, 104)
        frames.append(img)
    return frames


def circle_scene() -> list[Image.Image]:
    """Three frames; the number of red circles grows 2 -> 2 -> 3."""
    layout = [
        [("red", 100), ("blue", 180), ("red", 260)],
        [("red", 80), ("blue", 160), ("blue", 240), ("red", 320)],
        [("red", 70), ("red", 150), ("blue", 230), ("red", 310), ("blue", 385)],
    ]
    frames: list[Image.Image] = []
    for items in layout:
        img, draw = _blank_frame()
        for color, cx in items:
            fill = (215, 40, 40) if color == "red" else (40, 80, 210)
            draw.ellipse([cx - 22, 108, cx + 22, 152], fill=fill, outline=(40, 40, 40), width=2)
        frames.append(img)
    return frames


@cache
def _scene(name: str) -> tuple[Image.Image, ...]:
    if name == "pickup":
        return tuple(pickup_scene())
    if name == "circles":
        return tuple(circle_scene())
    raise KeyError(f"unknown scene {name!r}")


def scene_frames(name: str, indices: Sequence[int]) -> list[Image.Image]:
    frames = _scene(name)
    return [frames[i] for i in indices]


def frames_for(case: SmokeCase) -> list[Image.Image]:
    if case.scene is None:
        return []
    return scene_frames(case.scene, case.frame_indices)


def png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def chat_messages(question: str, frames: Sequence[Image.Image]) -> list[dict[str, Any]]:
    """One user turn: image parts in frame order, then the text question (string content if text-only)."""
    if not frames:
        return [{"role": "user", "content": question}]
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": png_data_url(img)}} for img in frames
    ]
    content.append({"type": "text", "text": question})
    return [{"role": "user", "content": content}]


_PICKUP_QUESTION = (
    "These are six sequential frames from a video, numbered 0 to 5 in order. {task} "
    "Answer with only {answer_format}."
)

CASES: tuple[SmokeCase, ...] = (
    SmokeCase(
        case_id="text_addition",
        description="Text-only arithmetic: 17 + 25.",
        category="text",
        scene=None,
        frame_indices=(),
        question="What is 17 + 25? Answer with only the number.",
        expected="42",
        answer_type="integer",
    ),
    SmokeCase(
        case_id="single_holding_yes",
        description="Single frame (pickup frame 4): the person is holding the lifted bag.",
        category="single_image",
        scene="pickup",
        frame_indices=(4,),
        question="Is the person holding a bag in this image? Answer with only yes or no.",
        expected="yes",
        answer_type="yes_no",
    ),
    SmokeCase(
        case_id="single_holding_no",
        description="Single frame (pickup frame 2): the person stands beside the bag but is not holding it.",
        category="single_image",
        scene="pickup",
        frame_indices=(2,),
        question="Is the person holding a bag in this image? Answer with only yes or no.",
        expected="no",
        answer_type="yes_no",
    ),
    SmokeCase(
        case_id="count_red_last",
        description="Three circle frames with 2, 2, 3 red circles; count red circles in the last frame.",
        category="multi_image",
        scene="circles",
        frame_indices=(0, 1, 2),
        question=(
            "These are three sequential frames from a video. How many red circles are in the "
            "last frame? Answer with only a number."
        ),
        expected="3",
        answer_type="integer",
    ),
    SmokeCase(
        case_id="pickup_first_lift",
        description="Pickup and movement: the bag is on the floor in frames 0-3 and first lifted in frame 4.",
        category="multi_image",
        scene="pickup",
        frame_indices=(0, 1, 2, 3, 4, 5),
        question=_PICKUP_QUESTION.format(
            task="A person picks up a brown bag. In which frame number is the bag first lifted off the floor?",
            answer_format="the frame number",
        ),
        expected="4",
        answer_type="integer",
    ),
    SmokeCase(
        case_id="pickup_before_after",
        description="Temporal ordering: the bag is picked up before the person walks away with it.",
        category="multi_image",
        scene="pickup",
        frame_indices=(0, 1, 2, 3, 4, 5),
        question=_PICKUP_QUESTION.format(
            task="Does the person pick up the bag before or after walking away with it?",
            answer_format="one word: before or after",
        ),
        expected="before",
        answer_type="choice",
        options=("before", "after"),
    ),
    SmokeCase(
        case_id="last_frame_state",
        description="State transition: in the last frame the bag is carried, not on the floor.",
        category="multi_image",
        scene="pickup",
        frame_indices=(0, 1, 2, 3, 4, 5),
        question=_PICKUP_QUESTION.format(
            task="In the last frame, is the bag on the floor or being carried by the person?",
            answer_format="one word: floor or carried",
        ),
        expected="carried",
        answer_type="choice",
        options=("floor", "carried"),
    ),
)
