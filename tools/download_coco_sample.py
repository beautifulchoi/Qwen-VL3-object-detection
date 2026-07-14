from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


COCO_BASE_URL = "http://images.cocodataset.org/val2017"
MIN_VALID_IMAGES = 8
IMAGE_IDS = (
    397133,
    37777,
    252219,
    87038,
    174482,
    403385,
    6040,
    324158,
    39769,
    139,
    285,
    632,
)


@dataclass(frozen=True, slots=True)
class CocoImage:
    image_id: int
    filename: str
    source_url: str


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/coco_sample"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    images_dir = args.output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    failures = []

    for image in _sample_images():
        image_path = images_dir / image.filename
        try:
            if args.force or not _is_readable_image(image_path):
                _download_file(image.source_url, image_path)
            width, height = _image_size(image_path)
        except (HTTPError, URLError, OSError) as error:
            failures.append(f"{image.filename}: {error}")
            continue
        entries.append(
            {
                "file_name": image.filename,
                "source_url": image.source_url,
                "coco_image_id": image.image_id,
                "width": width,
                "height": height,
            }
        )

    if len(entries) < MIN_VALID_IMAGES:
        detail = "; ".join(failures)
        raise SystemExit(f"downloaded {len(entries)} valid images, need at least {MIN_VALID_IMAGES}. {detail}")

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"images": entries}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path} with {len(entries)} images")
    return 0


def _sample_images() -> tuple[CocoImage, ...]:
    return tuple(
        CocoImage(
            image_id=image_id,
            filename=f"{image_id:012d}.jpg",
            source_url=f"{COCO_BASE_URL}/{image_id:012d}.jpg",
        )
        for image_id in IMAGE_IDS
    )


def _download_file(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": "qwen3-vl-detection-sample"})
    with urlopen(request, timeout=30) as response:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output)


def _is_readable_image(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        _image_size(path)
    except OSError:
        return False
    return True


def _image_size(path: Path) -> tuple[int, int]:
    image_module = import_module("PIL.Image")

    with image_module.open(path) as image:
        image.verify()
    with image_module.open(path) as image:
        return image.size


if __name__ == "__main__":
    raise SystemExit(main())
