# pyright: reportMissingImports=false, reportImplicitRelativeImport=false
from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Final

try:
    from .vlm_detection_core import Detection, relative_to_pixel_box
except ImportError:
    from vlm_detection_core import Detection, relative_to_pixel_box


COLORS: Final = (
    "red",
    "green",
    "blue",
    "orange",
    "magenta",
    "cyan",
    "yellow",
    "purple",
    "lime",
    "brown",
)


def draw_detections(image_path: Path, rendered_path: Path, detections: tuple[Detection, ...]) -> None:
    image_module = import_module("PIL.Image")
    draw_module = import_module("PIL.ImageDraw")
    font_module = import_module("PIL.ImageFont")

    with image_module.open(image_path) as image:
        rendered = image.convert("RGB")
    width, height = rendered.size
    draw = draw_module.Draw(rendered)
    font = font_module.load_default()
    for index, detection in enumerate(detections):
        box = relative_to_pixel_box(detection.bbox_relative, width=width, height=height)
        color = COLORS[index % len(COLORS)]
        draw.rectangle(box, outline=color, width=3)
        text_x = min(max(box[0] + 4, 0), max(width - 1, 0))
        text_y = max(box[1] - 14, 0)
        draw.rectangle((text_x, text_y, text_x + len(detection.label) * 7 + 6, text_y + 13), fill="black")
        draw.text((text_x + 3, text_y), detection.label, fill=color, font=font)
    rendered_path.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(rendered_path)
