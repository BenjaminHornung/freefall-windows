"""crop_zoom_jpeg must return JPEG bytes whose size matches the dimensions it
reports, including the max_edge cap that runs after crop and zoom."""

from io import BytesIO

from PIL import Image

from freefall.capture.annotate import crop_zoom_jpeg


def _jpeg(width: int, height: int, color=(120, 140, 160)) -> bytes:
    image = Image.new("RGB", (width, height), color)
    buf = BytesIO()
    image.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def _decoded_size(jpeg: bytes) -> tuple[int, int]:
    with Image.open(BytesIO(jpeg), formats=["JPEG"]) as image:
        image.load()
        return int(image.width), int(image.height)


def test_max_edge_downscale_returns_resized_bytes_with_matching_dimensions():
    raw = _jpeg(400, 300)
    out, width, height = crop_zoom_jpeg(raw, max_edge=100)
    assert (width, height) == (100, 75)
    assert _decoded_size(out) == (100, 75)


def test_max_edge_after_crop_reports_matching_dimensions():
    raw = _jpeg(400, 300)
    out, width, height = crop_zoom_jpeg(raw, crop=[20, 20, 200, 100], max_edge=64)
    assert (width, height) == (64, 32)
    assert _decoded_size(out) == (64, 32)


def test_max_edge_above_native_size_keeps_original_bytes():
    raw = _jpeg(400, 300)
    out, width, height = crop_zoom_jpeg(raw, max_edge=800)
    assert out == raw
    assert (width, height) == (400, 300)
    assert _decoded_size(out) == (400, 300)


def test_no_transform_keeps_original_bytes():
    raw = _jpeg(400, 300)
    out, width, height = crop_zoom_jpeg(raw)
    assert out == raw
    assert (width, height) == (400, 300)


def test_zoom_reports_matching_dimensions():
    raw = _jpeg(400, 300)
    out, width, height = crop_zoom_jpeg(raw, crop=[20, 20, 80, 60], zoom=2.0)
    assert (width, height) == (160, 120)
    assert _decoded_size(out) == (160, 120)
