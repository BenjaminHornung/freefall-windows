from __future__ import annotations

import pytest
import torch

from dexter_model.grounder import (
    HOLO_FORCED_PREFIX,
    ImageGeometry,
    build_coordinate_token_mask,
    build_forced_prefix,
    filter_result_by_confidence,
    is_coordinate_digit_piece,
    parse_holo_output,
    parse_model_output,
    parse_ui_venus_output,
)
from dexter_server.ground_runner import GroundRunner


class FakeTokenizer:
    def __init__(self, tokens: list[str], *, encode_override: list[int] | None = None) -> None:
        self._vocab = {token: idx for idx, token in enumerate(tokens)}
        self._reverse = {idx: token for token, idx in self._vocab.items()}
        self._encode_override = encode_override
        self.vocab_size = len(tokens)

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if self._encode_override is not None:
            return list(self._encode_override)
        return [self._vocab[text]] if text in self._vocab else [self._vocab[ch] for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._reverse.get(int(i), "") for i in ids)


@pytest.mark.parametrize(
    ("text", "expected_norm"),
    [
        ('{"x": 716, "y": 91}', (716, 91)),
        ('```json\n{"x":0,"y":1000}\n```', (0, 1000)),
        ('x=318, y=65', (318, 65)),
        ('coordinates 42.4 58.6', (42, 59)),
        ('{"x": 12, "y": 34} trailing', (12, 34)),
    ],
)
def test_parse_holo_json_and_fallbacks(text, expected_norm):
    parsed = parse_holo_output(text)
    assert parsed.found is True
    assert parsed.norm == expected_norm
    assert parsed.reason is None


def test_parse_holo_normalized_fraction_and_pixels():
    assert parse_holo_output('{"x": 0.25, "y": 0.5}').norm == (250, 500)
    parsed = parse_holo_output('{"x": 1440, "y": 900}', input_size=(1920, 1200))
    assert parsed.found is True
    assert parsed.norm == (750, 750)


def test_parse_holo_malformed_and_negative():
    for text in ("", "   ", "no coordinates here", '{"x": "bad", "y": 91}', "{\"x\": 716"):
        parsed = parse_holo_output(text)
        assert parsed.found is False
        assert parsed.norm is None
        assert parsed.reason == "parse"
    negative = parse_holo_output('{"x": -1, "y": -1}')
    assert negative.found is False
    assert negative.reason == "not_found"


@pytest.mark.parametrize(
    ("text", "found", "expected_norm", "expected_reason"),
    [
        ("[716, 91]", True, (716, 91), None),
        ("result: [ 42 , 58 ] done", True, (42, 58), None),
        ("[100, 200, 300, 400]", True, (200, 300), None),
        ("[-1, -1]", False, None, "not_found"),
        ("[-1,-1]", False, None, "not_found"),
        ("", False, None, "parse"),
        ("not a point", False, None, "parse"),
    ],
)
def test_parse_ui_venus_point_bbox_and_not_found(text, found, expected_norm, expected_reason):
    parsed = parse_ui_venus_output(text)
    assert parsed.found is found
    assert parsed.norm == expected_norm
    assert parsed.reason == expected_reason


def test_parse_ui_venus_pixel_fallback_and_dispatch():
    parsed = parse_ui_venus_output("[1440, 900]", input_size=(1920, 1200))
    assert parsed.found is True
    assert parsed.norm == (750, 750)
    assert parse_model_output("holo", '{"x": 716, "y": 91}').norm == (716, 91)
    assert parse_model_output("ui-venus", "[716, 91]").norm == (716, 91)
    with pytest.raises(ValueError, match="Unsupported model type"):
        parse_model_output("unknown", "[1,2]")


def test_image_geometry_resize_crop_and_padding():
    # Matches ff_p5b_model_bench.py convention: norm/1000 * dimension.
    identity = ImageGeometry.identity((1920, 1200))
    assert identity.map_norm((716, 91)) == (round(0.716 * 1920), round(0.091 * 1200))

    resized = ImageGeometry.resized((1920, 1200), max_edge=1280)
    assert resized.canvas_size == (1280, 800)
    assert resized.map_norm((716, 91)) == identity.map_norm((716, 91))

    cropped = ImageGeometry(
        original_size=(1000, 500),
        crop_box=(100, 50, 400, 200),
        resized_size=(800, 400),
    )
    assert cropped.map_norm((500, 500)) == (300, 150)
    assert cropped.map_norm((0, 0)) == (100, 50)

    padded = ImageGeometry(
        original_size=(1000, 500),
        crop_box=(0, 0, 1000, 500),
        resized_size=(100, 100),
        padded_size=(200, 100),
        pad_left=50,
    )
    # Canvas x=100 (center after 50px left pad) maps back to original x=500.
    assert padded.map_norm((500, 500)) == (500, 250)

    with pytest.raises(ValueError, match="crop_box"):
        ImageGeometry((100, 100), crop_box=(50, 0, 60, 10))


def test_parse_and_map_end_to_end():
    geometry = ImageGeometry.resized((1920, 1200), max_edge=1280)
    parsed = parse_ui_venus_output("[716, 91]")
    assert parsed.norm is not None
    assert geometry.map_norm(parsed.norm) == (1375, 109)


@pytest.mark.parametrize(
    ("found", "reason", "confidence", "min_conf", "expected"),
    [
        (True, None, 0.9, 0.0, (True, None)),
        (True, None, 0.9, 0.9, (True, None)),
        (True, None, 0.42, 0.5, (False, "low_confidence")),
        (False, "not_found", 0.9, 0.0, (False, "not_found")),
        (False, "parse", 0.0, 0.5, (False, "parse")),
    ],
)
def test_confidence_threshold_filtering(found, reason, confidence, min_conf, expected):
    assert filter_result_by_confidence(found, reason, confidence, min_conf) == expected


def test_forced_prefix_requires_tokenizer_agreement():
    tokenizer = FakeTokenizer(list('0123456789.-,:"{}xy[] abcdefghijklmnopqrstuvwxyz'))
    ids = build_forced_prefix(tokenizer, HOLO_FORCED_PREFIX)
    assert ids == [tokenizer.get_vocab()[ch] for ch in HOLO_FORCED_PREFIX]
    assert tokenizer.decode(ids) == HOLO_FORCED_PREFIX

    mismatched = FakeTokenizer(list('0123456789.-,:"{}xy[] '), encode_override=[1, 2])
    assert build_forced_prefix(mismatched, HOLO_FORCED_PREFIX) is None
    assert build_forced_prefix(tokenizer, "") is None


def test_coordinate_token_mask_helper():
    tokens = list('0123456789.-,:"{}xy[] abcdefghijklmnopqrstuvwxyz')
    tokenizer = FakeTokenizer(tokens)
    eos_id = tokenizer.get_vocab()["z"]
    holo_mask = build_coordinate_token_mask(
        tokenizer, "holo", extra_ids=[eos_id], vocab_size=len(tokens)
    )
    assert holo_mask.dtype == torch.bool
    assert holo_mask.shape == (len(tokens),)
    for ch in '0123456789.-,:"{}xy ':
        assert bool(holo_mask[tokenizer.get_vocab()[ch]])
    assert not bool(holo_mask[tokenizer.get_vocab()["a"]])
    assert bool(holo_mask[eos_id])

    venus_mask = build_coordinate_token_mask(
        tokenizer, "ui-venus", extra_ids=[eos_id], vocab_size=len(tokens)
    )
    for ch in "0123456789.-,[] ":
        assert bool(venus_mask[tokenizer.get_vocab()[ch]])
    for ch in '{}xy"a':
        assert not bool(venus_mask[tokenizer.get_vocab()[ch]])
    assert bool(venus_mask[eos_id])


def test_digit_piece_classifier():
    assert is_coordinate_digit_piece("716") is True
    assert is_coordinate_digit_piece("-1") is True
    assert is_coordinate_digit_piece('{"x":91') is True
    assert is_coordinate_digit_piece(",") is False
    assert is_coordinate_digit_piece('"y":') is False
    assert is_coordinate_digit_piece("hello") is False
    assert is_coordinate_digit_piece("") is False


def test_peak_estimate_contract_table():
    assert GroundRunner.peak_estimate_mb("holo-0.8b", "none") == 2740
    assert GroundRunner.peak_estimate_mb("holo-0.8b", "int8") == 2120
    assert GroundRunner.peak_estimate_mb("ui-venus-2b", "int8") == 3780
    assert GroundRunner.peak_estimate_mb("ui-venus-2b", "none") == 5504
    assert GroundRunner.peak_estimate_mb("holo", "bf16") == 2740
    with pytest.raises(ValueError, match="int4"):
        GroundRunner.peak_estimate_mb("holo-0.8b", "int4")
