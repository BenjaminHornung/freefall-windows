"""Generate the synthetic UI screenshots and target manifests under tests/fixtures/ground.

The images are drawn from scratch with Pillow: no third-party screenshots or
fonts are used. Re-run this script after changing a layout so the PNG and JSON
files in the repository stay in sync.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "dexter-server" / "server" / "tests" / "fixtures" / "ground"
WIDTH, HEIGHT = 1280, 800

BACKGROUND = (244, 247, 251)
SURFACE = (255, 255, 255)
MUTED_SURFACE = (241, 245, 249)
BORDER = (203, 213, 225)
TEXT = (15, 23, 42)
MUTED_TEXT = (71, 85, 105)
ACCENT = (37, 99, 235)
ACCENT_SOFT = (219, 234, 254)
DARK_BAR = (30, 41, 59)


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def draw_button(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    label: str,
    *,
    fill: tuple[int, int, int] = MUTED_SURFACE,
    outline: tuple[int, int, int] = BORDER,
    text_fill: tuple[int, int, int] = TEXT,
    text_size: int = 18,
) -> None:
    draw.rounded_rectangle(box, radius=8, fill=fill, outline=outline, width=1)
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    draw.text((cx, cy), label, fill=text_fill, font=font(text_size), anchor="mm")


def draw_label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    size: int = 18,
    fill: tuple[int, int, int] = TEXT,
    anchor: str = "lm",
) -> None:
    draw.text(xy, text, fill=fill, font=font(size), anchor=anchor)


def build_paint() -> tuple[Image.Image, list[dict], list[dict]]:
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 0, WIDTH, 40), fill=DARK_BAR)
    draw_label(draw, (18, 20), "Paint Studio - Untitled", size=19, fill=SURFACE)
    for index, colour in enumerate(((239, 68, 68), (234, 179, 8), (34, 197, 94))):
        cx = 1214 + index * 20
        draw.ellipse((cx - 6, 14, cx + 6, 26), fill=colour)

    draw.rectangle((0, 40, WIDTH, 72), fill=SURFACE)
    draw.line((0, 72, WIDTH, 72), fill=BORDER, width=1)
    menu_items = ("File", "Edit", "View", "Image", "Colors", "Help")
    for index, label in enumerate(menu_items):
        draw_label(draw, (24 + index * 82, 56), label, size=17, fill=MUTED_TEXT)

    draw.rectangle((0, 72, WIDTH, 128), fill=SURFACE)
    draw.line((0, 128, WIDTH, 128), fill=BORDER, width=1)
    toolbar = [
        ("New", (24, 82, 112, 120)),
        ("Open", (120, 82, 208, 120)),
    ]
    for label, box in toolbar:
        draw_button(draw, box, label, text_size=17)
    draw_button(
        draw, (216, 82, 304, 120), "Save", fill=ACCENT, outline=ACCENT, text_fill=SURFACE, text_size=17
    )
    for label, box in (("Undo", (328, 82, 416, 120)), ("Redo", (424, 82, 512, 120))):
        draw_button(draw, box, label, text_size=17)
    draw_button(draw, (552, 82, 704, 120), "Clear Canvas", text_size=17)

    draw.rectangle((0, 128, 144, HEIGHT), fill=SURFACE)
    draw.line((144, 128, 144, HEIGHT), fill=BORDER, width=1)
    tools = [
        ("Pencil", (24, 156, 120, 212)),
        ("Fill", (24, 224, 120, 280)),
        ("Text", (24, 292, 120, 348)),
        ("Eraser", (24, 360, 120, 416)),
        ("Picker", (24, 428, 120, 484)),
    ]
    for index, (label, box) in enumerate(tools):
        if label == "Fill":
            draw_button(
                draw, box, label, fill=ACCENT_SOFT, outline=ACCENT, text_fill=ACCENT, text_size=17
            )
        else:
            draw_button(draw, box, label, text_size=17)

    draw.rectangle((180, 164, 960, 760), fill=SURFACE, outline=BORDER, width=1)
    draw.ellipse((760, 230, 860, 330), fill=(250, 204, 21))
    draw.rectangle((300, 460, 620, 680), fill=(254, 240, 138), outline=(180, 83, 9), width=2)
    draw.polygon(((280, 460), (460, 340), (640, 460)), fill=(220, 38, 38))
    draw.rectangle((430, 580, 500, 680), fill=(120, 53, 15))
    draw.rectangle((330, 510, 400, 570), fill=(147, 197, 253), outline=(30, 64, 175), width=2)
    draw.rectangle((530, 510, 600, 570), fill=(147, 197, 253), outline=(30, 64, 175), width=2)
    draw.line((210, 720, 930, 720), fill=(148, 163, 184), width=2)

    draw.rectangle((984, 164, 1256, 760), fill=SURFACE, outline=BORDER, width=1)
    draw_label(draw, (1000, 190), "Colors", size=19, fill=TEXT)
    palette = [
        (15, 23, 42), (71, 85, 105), (203, 213, 225), (255, 255, 255),
        (220, 38, 38), (234, 88, 12), (234, 179, 8), (22, 163, 74),
        (5, 150, 105), (6, 182, 212), (37, 99, 235), (79, 70, 229),
        (124, 58, 237), (168, 85, 247), (219, 39, 119), (244, 114, 182),
        (120, 53, 15), (180, 83, 9), (250, 204, 21), (163, 230, 53),
    ]
    for index, colour in enumerate(palette):
        col = index % 4
        row = index // 4
        x0 = 1000 + col * 62
        y0 = 218 + row * 62
        draw.rectangle((x0, y0, x0 + 52, y0 + 52), fill=colour, outline=BORDER, width=1)
    draw_button(draw, (1000, 650, 1240, 700), "Clear Canvas", text_size=17)
    draw_button(draw, (1000, 710, 1240, 752), "Resize", text_size=17)

    draw.rectangle((0, 760, WIDTH, HEIGHT), fill=MUTED_SURFACE)
    draw.line((0, 760, WIDTH, 760), fill=BORDER, width=1)
    draw_label(draw, (24, 780), "Ready", size=16, fill=MUTED_TEXT)

    targets = [
        {
            "id": "paint_save",
            "target_text": "Save",
            "instruction": "Click the Save button",
            "expected_point": [260, 101],
            "bbox": [216, 82, 304, 120],
        },
        {
            "id": "paint_fill",
            "target_text": "Fill",
            "instruction": "Click the Fill tool",
            "expected_point": [72, 252],
            "bbox": [24, 224, 120, 280],
        },
        {
            "id": "paint_text",
            "target_text": "Text",
            "instruction": "Click the Text tool",
            "expected_point": [72, 320],
            "bbox": [24, 292, 120, 348],
        },
        {
            "id": "paint_clear",
            "target_text": "Clear Canvas",
            "instruction": "Click the Clear Canvas button in the Colors panel",
            "expected_point": [1120, 675],
            "bbox": [1000, 650, 1240, 700],
        },
    ]
    negatives = [
        {
            "id": "neg_paint_print",
            "instruction": 'Click the "Print" button',
        }
    ]
    return image, targets, negatives


def build_dialog() -> tuple[Image.Image, list[dict], list[dict]]:
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 0, WIDTH, 44), fill=DARK_BAR)
    draw_label(draw, (18, 22), "Paint Studio - Untitled", size=19, fill=SURFACE)
    draw.rectangle((180, 120, 960, 740), fill=SURFACE, outline=BORDER, width=1)
    draw.rectangle((984, 120, 1256, 740), fill=SURFACE, outline=BORDER, width=1)
    for index in range(6):
        draw.rectangle((220, 170 + index * 58, 900, 206 + index * 58), fill=MUTED_SURFACE)

    veil = Image.new("RGBA", (WIDTH, HEIGHT), (15, 23, 42, 120))
    image = Image.alpha_composite(image.convert("RGBA"), veil).convert("RGB")
    draw = ImageDraw.Draw(image)

    draw.rounded_rectangle((360, 220, 920, 580), radius=14, fill=SURFACE, outline=BORDER, width=1)
    draw_label(draw, (402, 268), "Save Changes?", size=28, fill=TEXT)
    draw.line((402, 306, 878, 306), fill=BORDER, width=1)
    draw_label(
        draw,
        (402, 352),
        "Do you want to save your changes before closing?",
        size=21,
        fill=MUTED_TEXT,
    )
    draw_label(
        draw,
        (402, 390),
        "Unsaved changes will be lost if you discard them.",
        size=17,
        fill=MUTED_TEXT,
    )
    draw_button(draw, (540, 490, 670, 546), "Cancel", text_size=20)
    draw_button(
        draw, (690, 490, 820, 546), "Save", fill=ACCENT, outline=ACCENT, text_fill=SURFACE, text_size=20
    )

    targets = [
        {
            "id": "dialog_save",
            "target_text": "Save",
            "instruction": 'Click the "Save" button',
            "expected_point": [755, 518],
            "bbox": [690, 490, 820, 546],
        },
        {
            "id": "dialog_cancel",
            "target_text": "Cancel",
            "instruction": 'Click the "Cancel" button',
            "expected_point": [605, 518],
            "bbox": [540, 490, 670, 546],
        },
    ]
    negatives = [
        {
            "id": "neg_dialog_delete",
            "instruction": 'Click the "Delete" button',
        }
    ]
    return image, targets, negatives


def build_settings() -> tuple[Image.Image, list[dict], list[dict]]:
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 0, WIDTH, 56), fill=SURFACE)
    draw.line((0, 56, WIDTH, 56), fill=BORDER, width=1)
    draw_label(draw, (32, 28), "Settings", size=24, fill=TEXT)

    draw.rectangle((0, 56, 260, HEIGHT), fill=SURFACE)
    draw.line((260, 56, 260, HEIGHT), fill=BORDER, width=1)
    nav = ("General", "Audio", "Display", "Network", "Privacy")
    for index, label in enumerate(nav):
        y0 = 88 + index * 64
        box = (18, y0, 242, y0 + 46)
        if label == "General":
            draw.rounded_rectangle(box, radius=8, fill=ACCENT_SOFT, outline=ACCENT, width=1)
            draw_label(draw, (40, y0 + 23), label, size=18, fill=ACCENT)
        else:
            draw_label(draw, (40, y0 + 23), label, size=18, fill=MUTED_TEXT)

    draw_label(draw, (304, 102), "General", size=26, fill=TEXT)
    draw_label(draw, (304, 132), "Manage application preferences", size=16, fill=MUTED_TEXT)

    draw.rounded_rectangle((296, 164, 968, 692), radius=10, fill=SURFACE, outline=BORDER, width=1)
    draw_label(draw, (328, 210), "Username", size=18, fill=TEXT)
    draw.rounded_rectangle((620, 186, 932, 230), radius=6, fill=SURFACE, outline=BORDER, width=1)
    draw_label(draw, (640, 208), "alex", size=18, fill=TEXT)

    draw_label(draw, (328, 282), "Language", size=18, fill=TEXT)
    draw.rounded_rectangle((620, 258, 932, 302), radius=6, fill=SURFACE, outline=BORDER, width=1)
    draw_label(draw, (640, 280), "English", size=18, fill=TEXT)
    draw.polygon(((900, 274), (914, 274), (907, 288)), fill=MUTED_TEXT)

    draw_label(draw, (328, 354), "Theme", size=18, fill=TEXT)
    draw_button(draw, (620, 332, 760, 376), "Light", fill=ACCENT_SOFT, outline=ACCENT, text_fill=ACCENT)
    draw_button(draw, (772, 332, 912, 376), "Dark")

    draw_label(draw, (328, 426), "Start with Windows", size=18, fill=TEXT)
    draw.rectangle((620, 408, 644, 432), outline=BORDER, width=2, fill=SURFACE)

    draw_label(draw, (328, 500), "Check for updates", size=18, fill=TEXT)
    draw.rounded_rectangle((872, 490, 932, 520), radius=15, fill=ACCENT, outline=ACCENT, width=1)
    draw.ellipse((904, 493, 929, 518), fill=SURFACE)

    draw_button(draw, (640, 716, 760, 768), "Reset", text_size=19)
    draw_button(
        draw, (780, 716, 920, 768), "Apply", fill=ACCENT, outline=ACCENT, text_fill=SURFACE, text_size=19
    )

    targets = [
        {
            "id": "settings_apply",
            "target_text": "Apply",
            "instruction": 'Click the "Apply" button',
            "expected_point": [850, 742],
            "bbox": [780, 716, 920, 768],
        },
        {
            "id": "settings_reset",
            "target_text": "Reset",
            "instruction": 'Click the "Reset" button',
            "expected_point": [700, 742],
            "bbox": [640, 716, 760, 768],
        },
        {
            "id": "settings_dark",
            "target_text": "Dark",
            "instruction": 'Select the "Dark" theme',
            "expected_point": [842, 354],
            "bbox": [772, 332, 912, 376],
        },
    ]
    negatives = [
        {
            "id": "neg_settings_bluetooth",
            "instruction": 'Click the "Bluetooth" tab',
        }
    ]
    return image, targets, negatives


def save_fixture(name: str, image: Image.Image, targets: list[dict], negatives: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{name}.png"
    image.save(png_path, format="PNG", optimize=True)
    manifest = {
        "image": png_path.name,
        "width": WIDTH,
        "height": HEIGHT,
        "license": (
            "Synthetic screenshot drawn with Pillow (scripts/generate_ground_fixtures.py); "
            "no third-party image content."
        ),
        "point_note": (
            "expected_point is an approximate center in image pixels for the named "
            "control; a predicted point inside the matching bbox counts as a hit."
        ),
        "targets": targets,
        "negative_targets": negatives,
    }
    (OUT_DIR / f"{name}.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    for name, builder in (
        ("paint", build_paint),
        ("dialog", build_dialog),
        ("settings", build_settings),
    ):
        image, targets, negatives = builder()
        save_fixture(name, image, targets, negatives)


if __name__ == "__main__":
    main()
