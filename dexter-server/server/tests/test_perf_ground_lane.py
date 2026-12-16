"""CPU-only tests for the launch line and the image path of the Deixis lane.

Nothing here starts ``llama-server``, loads a GGUF or touches CUDA: ``command()``
is pure argv construction and ``prepare_image`` is Pillow on bytes the test made.
Run with ``CUDA_VISIBLE_DEVICES=-1``.
"""

import io
from pathlib import Path

import pytest
from PIL import Image

from dexter_model.grounder import ImageGeometry
from dexter_server import deixis_runner
from dexter_server.deixis_runner import (
    BATCH_SIZE,
    DEFAULT_IMAGE_MIN_TOKENS,
    DEFAULT_MAX_EDGE,
    FLASH_ATTN,
    IMAGE_MIN_TOKENS_VARIABLE,
    UBATCH_SIZE,
    DeixisPaths,
    DeixisRunner,
    prepare_image,
)

PATHS = DeixisPaths(
    llama_exe=Path("llama-server.exe"),
    model=Path("Deixis-0.8B-Q4_K_M.gguf"),
    mmproj=Path("mmproj-Deixis-0.8B-Q8_0.gguf"),
)
FLASH_ATTN_VALUES = ("on", "off", "auto")


def jpeg(size: tuple[int, int], *, shade: int = 128, fmt: str = "JPEG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (shade, shade, shade)).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def runner():
    """A runner whose ``command()`` never reaches a real child."""
    lane = DeixisRunner(paths=PATHS, device="cuda:0")
    yield lane
    lane.close()


def flag_value(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


# ---------------------------------------------------------------------------
# The launch line
# ---------------------------------------------------------------------------


def test_the_launch_line_asks_for_flash_attention_and_pinned_batches(runner):
    command = runner.command(8123)
    assert flag_value(command, "--flash-attn") == FLASH_ATTN
    assert flag_value(command, "-b") == str(BATCH_SIZE)
    assert flag_value(command, "-ub") == str(UBATCH_SIZE)


def test_the_performance_flags_are_values_llama_server_accepts():
    # llama-server rejects anything else with "unknown value for --flash-attn".
    assert FLASH_ATTN in FLASH_ATTN_VALUES
    assert isinstance(BATCH_SIZE, int) and BATCH_SIZE > 0
    assert isinstance(UBATCH_SIZE, int) and 0 < UBATCH_SIZE <= BATCH_SIZE


def test_every_flag_the_lane_always_had_is_still_on_the_line(runner):
    command = runner.command(8123)
    for flag, value in (
        ("-m", str(PATHS.model)),
        ("--mmproj", str(PATHS.mmproj)),
        ("--host", "127.0.0.1"),
        ("--port", "8123"),
        ("--device", "CUDA0"),
        ("-ngl", "99"),
        ("--ctx-size", "4096"),
        ("--reasoning-budget", "0"),
        ("--parallel", "1"),
        ("--no-webui", None),
        ("--image-min-tokens", str(DEFAULT_IMAGE_MIN_TOKENS)),
    ):
        assert flag in command
        if value is not None:
            assert flag_value(command, flag) == value


def test_image_min_tokens_keeps_its_value_and_its_override(runner, monkeypatch):
    assert flag_value(runner.command(8123), "--image-min-tokens") == "1024"
    monkeypatch.setenv(IMAGE_MIN_TOKENS_VARIABLE, "2048")
    lane = DeixisRunner(
        paths=PATHS, device="cuda:0", image_min_tokens=deixis_runner.default_image_min_tokens()
    )
    try:
        assert flag_value(lane.command(8123), "--image-min-tokens") == "2048"
    finally:
        lane.close()


# ---------------------------------------------------------------------------
# The image path
# ---------------------------------------------------------------------------


def test_a_frame_the_capturer_already_capped_is_handed_on_untouched():
    """brain caps the frame at 1280 px, so the lane must not touch it at all."""
    frame = jpeg((1280, 800))
    prepared, geometry, prep_ms = prepare_image(frame, DEFAULT_MAX_EDGE)
    assert prepared is frame
    assert geometry.original_size == (1280, 800)
    assert geometry.content_size == (1280, 800)
    assert geometry.map_norm((500, 500)) == (640, 400)
    assert prep_ms >= 0.0


def test_a_capped_frame_is_never_decoded(monkeypatch):
    """The passthrough is decided from the JPEG header, not from the pixels."""
    frame = jpeg((1280, 800))
    decoded: list[tuple[int, int]] = []
    original = Image.Image.convert

    def convert(self, *args, **kwargs):
        decoded.append(self.size)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "convert", convert)
    prepared, _, _ = prepare_image(frame, DEFAULT_MAX_EDGE)
    assert prepared is frame
    assert decoded == []


def test_a_1440x900_screenshot_is_capped_and_re_encoded():
    screenshot = jpeg((1440, 900))
    prepared, geometry, _ = prepare_image(screenshot, DEFAULT_MAX_EDGE)
    assert prepared is not screenshot
    assert geometry.content_size == (1280, 800)
    assert Image.open(io.BytesIO(prepared)).size == (1280, 800)
    # The click still lands in original pixels of the 1440x900 screen.
    assert geometry.map_norm((0, 0)) == (0, 0)
    assert geometry.map_norm((1000, 1000)) == (1439, 899)


def test_a_2560x1440_screenshot_is_capped_to_1280x720():
    screenshot = jpeg((2560, 1440))
    prepared, geometry, _ = prepare_image(screenshot, DEFAULT_MAX_EDGE)
    assert geometry.content_size == (1280, 720)
    assert Image.open(io.BytesIO(prepared)).size == (1280, 720)
    assert ImageGeometry.resized((2560, 1440), DEFAULT_MAX_EDGE) == geometry
