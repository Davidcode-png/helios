from __future__ import annotations

import pytest

from helios.answers import (
    normalise_answer,
    parse_yes_no,
    validate_choice,
    validate_integer,
    validate_yes_no,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("4", "4"),
        ("  4 \n", "4"),
        ("Frame 4", "frame 4"),
        ("The answer is 4.", "the answer is 4"),
        ("**Yes!**", "yes"),
        ("**4**", "4"),
        ('"Before"', "before"),
        ("`carried`", "carried"),
        ("The  answer   is\n4", "the answer is 4"),
        ("4.", "4"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_normalise_answer(raw, expected):
    assert normalise_answer(raw) == expected


def test_normalise_answer_strips_closed_think_block():
    raw = "<think>maybe 4 or 5</think>\n\n**4**"
    assert normalise_answer(raw) == "4"
    assert normalise_answer("<THINK>no</THINK>yes") == "yes"


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("4", 4),
        ("Frame 4", 4),
        ("The answer is 4.", 4),
        ("frame number 4", 4),
        ("**4**", 4),
        (" 42\n", 42),
        ("-3", -3),
    ],
)
def test_validate_integer_accepts(answer, expected):
    assert validate_integer(answer, expected)


@pytest.mark.parametrize(
    "answer",
    ["", "five", "14", "-4", "4.0", "4 or 5", "frames 0 to 5", "2, 3, 4", "frame number", "4.5"],
)
def test_validate_integer_rejects(answer):
    assert not validate_integer(answer, 4)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("yes", True),
        ("Yes.", True),
        ("The answer is yes.", True),
        ("YES!", True),
        ("true", True),
        ("no", False),
        ("No, the person is not holding a bag.", False),
        ("The answer is no.", False),
        ("FALSE", False),
    ],
)
def test_validate_yes_no(answer, expected):
    assert validate_yes_no(answer, expected)
    assert not validate_yes_no(answer, not expected)


@pytest.mark.parametrize(
    "answer", ["", "maybe", "yes or no", "no, actually yes", "not holding", "4"]
)
def test_validate_yes_no_rejects_ambiguous_or_missing(answer):
    assert not validate_yes_no(answer, True)
    assert not validate_yes_no(answer, False)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Yes.", True),
        ("No, the person is not holding a bag.", False),
        ("yes or no", None),
        ("", None),
        ("maybe", None),
        ("4", None),
    ],
)
def test_parse_yes_no(answer, expected):
    assert parse_yes_no(answer) is expected


def test_validate_choice():
    options = ("before", "after")
    assert validate_choice("Before.", "before", options)
    assert validate_choice("The bag is picked up before walking away.", "before", options)
    assert not validate_choice("after", "before", options)
    assert not validate_choice("before or after", "before", options)
    assert not validate_choice("", "before", options)
    state_options = ("floor", "carried")
    assert validate_choice("The bag is being carried by the person.", "carried", state_options)
    assert not validate_choice("floor", "carried", state_options)


def test_validate_choice_requires_expected_in_options():
    with pytest.raises(ValueError, match="during"):
        validate_choice("before", "during", ("before", "after"))
