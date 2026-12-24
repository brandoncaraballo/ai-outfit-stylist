from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from brand_search import analyze_brand_product, extract_visible_text
from vision import analyze_clothing_image, detect_dominant_colors


def main() -> None:
    parser = argparse.ArgumentParser(description="Print ClosetAI analysis for one image.")
    parser.add_argument(
        "image",
        nargs="?",
        help="Path to a clothing image. If omitted, a synthetic logo test image is used.",
    )
    args = parser.parse_args()

    image_path = Path(args.image) if args.image else make_sample_image()
    garment = analyze_clothing_image(image_path, filename=image_path.name)
    brand = analyze_brand_product(
        image_path, filename=image_path.name, garment_analysis=garment, include_search=False
    )
    colors = detect_dominant_colors(image_path)
    ocr_text = extract_visible_text(image_path)

    print(
        json.dumps(
            {
                "image": str(image_path),
                "ocr_text": ocr_text,
                "brand_analysis": brand,
                "color_analysis": colors,
                "garment_analysis": garment,
            },
            indent=2,
        )
    )


def make_sample_image() -> Path:
    path = Path("debug_sample_nike_tee.jpg")
    image = Image.new("RGB", (900, 1100), "#121F40")
    draw = ImageDraw.Draw(image)
    draw.rectangle((120, 150, 780, 950), fill="#121F40")
    draw.rectangle((260, 430, 640, 570), fill="#F0EFE8")
    draw.text((350, 470), "NIKE", fill="#111111")
    image.save(path, quality=95)
    return path


if __name__ == "__main__":
    main()
