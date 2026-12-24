from __future__ import annotations

import base64
import json
import math
import os
from io import BytesIO
from pathlib import Path
from statistics import mean
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageOps, UnidentifiedImageError

from stylist import AESTHETICS, CATEGORIES, COLORS, FORMALITIES, MATERIALS, PATTERNS, SEASONS


load_dotenv(Path(__file__).with_name(".env"))

COLOR_PALETTE = {
    "Black": (24, 21, 19),
    "White": (242, 239, 232),
    "Ivory": (234, 224, 207),
    "Gray": (128, 128, 128),
    "Navy": (26, 43, 75),
    "Denim": (62, 95, 135),
    "Brown": (104, 72, 49),
    "Beige": (191, 172, 143),
    "Camel": (176, 128, 82),
    "Olive": (91, 98, 65),
    "Red": (170, 39, 41),
    "Burgundy": (103, 28, 44),
    "Pink": (210, 128, 153),
    "Orange": (205, 109, 46),
    "Yellow": (210, 179, 71),
    "Green": (61, 121, 83),
    "Blue": (48, 107, 176),
    "Purple": (105, 75, 142),
    "Metallic": (176, 164, 145),
}

FILENAME_CATEGORY_HINTS = {
    "shoe": "Shoes",
    "sneaker": "Shoes",
    "boot": "Shoes",
    "loafer": "Shoes",
    "shirt": "Top",
    "tee": "Top",
    "top": "Top",
    "blouse": "Top",
    "hoodie": "Top",
    "sweater": "Top",
    "pant": "Bottom",
    "jean": "Bottom",
    "trouser": "Bottom",
    "short": "Bottom",
    "skirt": "Bottom",
    "jacket": "Outerwear",
    "coat": "Outerwear",
    "blazer": "Outerwear",
    "bag": "Accessory",
    "belt": "Accessory",
    "hat": "Accessory",
    "watch": "Accessory",
    "cap": "Accessory",
}

FILENAME_MATERIAL_HINTS = {
    "denim": "Denim",
    "jean": "Denim",
    "leather": "Leather",
    "suede": "Suede",
    "wool": "Wool",
    "linen": "Linen",
    "silk": "Silk",
    "knit": "Knit",
    "cotton": "Cotton",
    "canvas": "Canvas",
}


def analyze_clothing_image(
    image_source: bytes | str | Path, filename: str = "", *, allow_cloud: bool = False
) -> dict[str, Any]:
    """Analyze a clothing image with evidence-based local vision and optional OpenAI Vision."""
    image_bytes = read_image_bytes(image_source)
    local_result = analyze_locally(image_bytes, filename)
    if allow_cloud and os.environ.get("OPENAI_API_KEY"):
        openai_result = analyze_with_openai(image_bytes, "garment")
        if openai_result:
            return merge_openai_result(local_result, openai_result)
    return local_result


def analyze_with_openai(image_bytes: bytes, filename: str) -> dict[str, Any] | None:
    """Optional OpenAI Vision integration. The local color engine remains the source of color percentages."""
    try:
        from openai import OpenAI

        client = OpenAI()
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        prompt = """
You are helping identify a clothing item from an uploaded image.

Return JSON only.

Focus only on visible evidence.

Important rules:

* Read any visible text, logo, tag, label, or graphic.
* Do not guess brands from style alone.
* If brand text is visible, transcribe it exactly.
* If brand is not clearly visible, return "unknown".
* List every meaningful color visible on the garment.
* If an item is solid color, return pattern as "solid".
* Do not invent patterns.
* Do not use the background, floor, bed, lighting, shadow, skin, or hanger.
* Confidence must reflect evidence.
* Never return the same confidence every time.

Return:

{
"visible_text": [],
"possible_brand": {
"value": "",
"confidence": 0.0,
"evidence": ""
},
"product_name": {
"value": "",
"confidence": 0.0,
"evidence": ""
},
"category": {
"value": "",
"confidence": 0.0
},
"colors": [
{
"value": "",
"confidence": 0.0,
"evidence": ""
}
],
"pattern": {
"value": "",
"confidence": 0.0,
"evidence": ""
},
"material": {
"value": "",
"confidence": 0.0
},
"formality": {
"value": "",
"confidence": 0.0
}
}
""".strip()
        response = client.responses.create(
            model=os.environ.get("OPENAI_VISION_MODEL", "gpt-5.5"),
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": f"{prompt}\n\nFilename: {filename}"},
                        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"},
                    ],
                }
            ],
        )
        parsed = json.loads(response.output_text)
        return normalize_openai_result(parsed)
    except Exception:
        return None


def analyze_locally(image_bytes: bytes, filename: str) -> dict[str, Any]:
    """Local fallback based on foreground color clustering, aspect ratio, and texture evidence."""
    image = open_image(image_bytes)
    color_analysis = detect_dominant_colors(image_bytes)
    primary = color_analysis["primary_color"]["value"]
    secondary = [color["value"] for color in color_analysis["secondary_colors"]]
    category, category_confidence = detect_category(image, filename)
    pattern_info = detect_pattern(image, color_analysis)
    material, material_confidence = detect_material(filename, primary, pattern_info["value"])
    season = infer_season(primary, secondary, material)
    formality = infer_formality(category, material, pattern_info["value"], primary)
    style = infer_style(primary, secondary, category, material, pattern_info["value"], formality)
    confidence_parts = [
        color_analysis["primary_color"]["confidence"],
        category_confidence,
        pattern_info["confidence"],
    ]
    if material_confidence > 0:
        confidence_parts.append(material_confidence)

    return normalize_result(
        {
            "category": category,
            "primary_color": primary,
            "secondary_colors": secondary,
            "all_detected_colors": color_analysis["all_detected_colors"],
            "color_analysis": color_analysis,
            "season": season,
            "formality": formality,
            "style": style,
            "material": material,
            "pattern": pattern_info["value"],
            "confidence": mean(confidence_parts),
            "attribute_confidences": {
                "category": category_confidence,
                "primary_color": color_analysis["primary_color"]["confidence"],
                "pattern": pattern_info["confidence"],
                "material": material_confidence,
            },
            "confidence_evidence": [
                color_analysis.get("evidence", ""),
                pattern_info.get("evidence", ""),
                f"Category confidence came from {'filename text' if filename_category_hint(filename) else 'image aspect ratio'}: {category_confidence:.2f}.",
            ],
        },
        source="local_vision",
    )


def detect_dominant_colors(image_source: bytes | str | Path | Image.Image) -> dict[str, Any]:
    """Return foreground-focused color clusters and percentages for meaningful clothing colors."""
    image = (
        image_source
        if isinstance(image_source, Image.Image)
        else open_image(read_image_bytes(image_source))
    )
    work = image.copy()
    work.thumbnail((420, 420))
    array = np.asarray(work.convert("RGB"))
    pixels = foreground_pixels(array)
    if len(pixels) == 0:
        pixels = array.reshape(-1, 3)

    clusters = cluster_pixels(pixels)
    aggregated = aggregate_color_clusters(clusters)
    meaningful = [color for color in aggregated if color["percentage"] >= 0.08]
    if not meaningful and aggregated:
        meaningful = [aggregated[0]]

    primary = meaningful[0] if meaningful else color_record("Black", COLOR_PALETTE["Black"], 1, 1)
    secondary = meaningful[1:]
    all_detected = [color for color in aggregated if color["percentage"] >= 0.03]
    if primary not in all_detected:
        all_detected.insert(0, primary)

    return {
        "primary_color": primary,
        "secondary_colors": secondary,
        "all_detected_colors": all_detected,
        "valid_pixel_count": int(len(pixels)),
        "evidence": (
            f"Primary color uses {primary['percentage']:.0%} of foreground-focused pixels; "
            f"{len(meaningful)} color(s) met the 8% importance cutoff."
        ),
    }


def read_image_bytes(image_source: bytes | str | Path) -> bytes:
    if isinstance(image_source, bytes):
        return image_source
    return Path(image_source).read_bytes()


def open_image(image_bytes: bytes) -> Image.Image:
    try:
        image = Image.open(BytesIO(image_bytes))
        return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Unable to analyze this image format.") from exc


def foreground_pixels(array: np.ndarray) -> np.ndarray:
    height, width, _ = array.shape
    y_margin = max(1, int(height * 0.06))
    x_margin = max(1, int(width * 0.06))
    center = array[y_margin : height - y_margin, x_margin : width - x_margin]
    if center.size == 0:
        center = array

    corners = np.concatenate(
        [
            array[:y_margin, :x_margin].reshape(-1, 3),
            array[:y_margin, width - x_margin :].reshape(-1, 3),
            array[height - y_margin :, :x_margin].reshape(-1, 3),
            array[height - y_margin :, width - x_margin :].reshape(-1, 3),
        ],
        axis=0,
    )
    corner_median = np.median(corners, axis=0)
    corner_std = float(np.mean(np.std(corners, axis=0)))
    brightness = float(np.mean(corner_median))
    saturation = color_saturation(corner_median)

    flat = center.reshape(-1, 3)
    if corner_std < 16 and (brightness > 218 or saturation < 0.08):
        distances = np.linalg.norm(flat.astype(float) - corner_median.astype(float), axis=1)
        flat = flat[distances > max(28, corner_std * 2.2)]
    if len(flat) < max(150, center.reshape(-1, 3).shape[0] * 0.18):
        flat = center.reshape(-1, 3)
    return flat


def color_saturation(rgb: np.ndarray) -> float:
    maximum = float(np.max(rgb))
    minimum = float(np.min(rgb))
    return 0.0 if maximum == 0 else (maximum - minimum) / maximum


def cluster_pixels(pixels: np.ndarray) -> list[dict[str, Any]]:
    sample = pixels.astype(np.float32)
    if len(sample) > 12000:
        step = max(1, len(sample) // 12000)
        sample = sample[::step]

    unique_count = len(np.unique(sample.astype(np.uint8), axis=0))
    cluster_count = min(7, max(2, int(math.sqrt(max(unique_count, 2)))))
    cluster_count = min(cluster_count, len(sample))
    if cluster_count <= 1:
        center = sample.mean(axis=0)
        return [{"rgb": center, "count": len(sample)}]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 24, 1.0)
    _, labels, centers = cv2.kmeans(sample, cluster_count, None, criteria, 4, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.flatten(), minlength=cluster_count)
    return [
        {"rgb": centers[index], "count": int(counts[index])}
        for index in range(cluster_count)
        if counts[index] > 0
    ]


def aggregate_color_clusters(clusters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    total = sum(cluster["count"] for cluster in clusters) or 1
    by_name: dict[str, dict[str, Any]] = {}
    for cluster in clusters:
        rgb = tuple(int(round(value)) for value in cluster["rgb"])
        name = nearest_color(rgb)
        if name not in by_name:
            by_name[name] = {"name": name, "rgb_sum": np.zeros(3), "count": 0}
        by_name[name]["rgb_sum"] += np.asarray(rgb) * cluster["count"]
        by_name[name]["count"] += cluster["count"]

    records = []
    for data in by_name.values():
        count = data["count"]
        rgb = (data["rgb_sum"] / max(count, 1)).round().astype(int)
        records.append(color_record(data["name"], rgb.tolist(), count, total))
    return sorted(records, key=lambda color: color["percentage"], reverse=True)


def color_record(
    name: str, rgb: tuple[int, int, int] | list[int], count: int, total: int
) -> dict[str, Any]:
    percentage = round(count / max(total, 1), 4)
    return {
        "value": name,
        "rgb": [int(channel) for channel in rgb],
        "percentage": percentage,
        "confidence": percentage,
    }


def nearest_color(pixel: tuple[int, int, int]) -> str:
    r, g, b = pixel
    return min(
        COLOR_PALETTE,
        key=lambda name: (
            (r - COLOR_PALETTE[name][0]) ** 2
            + (g - COLOR_PALETTE[name][1]) ** 2
            + (b - COLOR_PALETTE[name][2]) ** 2
        ),
    )


def filename_category_hint(filename: str) -> str:
    text = filename.lower()
    for hint, category in FILENAME_CATEGORY_HINTS.items():
        if hint in text:
            return category
    return ""


def detect_category(image: Image.Image, filename: str) -> tuple[str, float]:
    hinted = filename_category_hint(filename)
    if hinted:
        text_strength = min(len(filename) / 36, 1)
        return hinted, clamp(0.48 + text_strength * 0.34)

    width, height = image.size
    ratio = width / max(height, 1)
    shoe_score = clamp((ratio - 1.2) / 0.8)
    bottom_score = clamp((0.78 - ratio) / 0.44)
    if shoe_score > bottom_score and shoe_score > 0:
        return "Shoes", clamp(shoe_score)
    if bottom_score > shoe_score and bottom_score > 0:
        return "Bottom", clamp(bottom_score)
    top_balance = 1 - min(abs(ratio - 0.86) / 0.86, 1)
    return "Top", clamp(top_balance)


def detect_material(filename: str, primary: str, pattern: str) -> tuple[str, float]:
    text = filename.lower()
    for hint, material in FILENAME_MATERIAL_HINTS.items():
        if hint in text:
            return material, clamp(0.42 + min(len(hint) / 14, 1) * 0.36)
    if primary == "Denim":
        return "Denim", 0.0
    if primary in {"Black", "Brown"} and pattern == "Textured":
        return "Leather", 0.0
    return "Unknown", 0.0


def detect_pattern(image: Image.Image, color_analysis: dict[str, Any]) -> dict[str, Any]:
    gray = np.asarray(image.resize((180, 180)).convert("L"))
    edges = cv2.Canny(gray, 60, 150)
    edge_density = float(np.count_nonzero(edges)) / edges.size
    laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    color_percentages = [
        color["percentage"] for color in color_analysis.get("all_detected_colors", [])
    ]
    primary_share = color_analysis["primary_color"]["percentage"]
    color_entropy = -sum(p * math.log(max(p, 0.0001)) for p in color_percentages)
    important_color_count = len([p for p in color_percentages if p >= 0.08])

    solid_evidence = clamp(primary_share * (1 - min(edge_density / 0.18, 1)))
    graphic_evidence = clamp((edge_density / 0.22) * 0.55 + min(color_entropy / 1.4, 1) * 0.45)
    texture_evidence = clamp((laplacian_variance / 950) * (1 - min(color_entropy / 1.3, 1) * 0.35))

    if (
        important_color_count == 1
        and solid_evidence >= graphic_evidence
        and solid_evidence >= texture_evidence
    ):
        value = "Solid"
        confidence = solid_evidence
    elif important_color_count >= 3 and graphic_evidence >= texture_evidence:
        value = "Graphic" if edge_density > 0.12 else "Patterned"
        confidence = graphic_evidence
    else:
        value = "Textured" if texture_evidence >= graphic_evidence else "Patterned"
        confidence = max(texture_evidence, graphic_evidence)

    return {
        "value": value,
        "confidence": round(confidence, 2),
        "evidence": (
            f"Pattern confidence uses edge density {edge_density:.3f}, "
            f"texture variance {laplacian_variance:.1f}, color entropy {color_entropy:.2f}, "
            f"and {important_color_count} important color(s)."
        ),
    }


def infer_season(primary: str, secondary: list[str], material: str) -> str:
    palette = {primary, *secondary}
    if material in {"Linen", "Canvas"} or palette & {"White", "Ivory", "Yellow", "Pink", "Blue"}:
        return "Summer"
    if material in {"Wool", "Leather", "Suede"} or palette & {"Black", "Navy", "Burgundy"}:
        return "Winter"
    if palette & {"Brown", "Camel", "Olive", "Orange"}:
        return "Fall"
    return "All Season"


def infer_formality(category: str, material: str, pattern: str, primary: str) -> str:
    if category == "Shoes" and material in {"Canvas", "Nylon"}:
        return "Casual"
    if material in {"Silk", "Wool", "Leather", "Suede"} and pattern == "Solid":
        return "Business Casual"
    if pattern in {"Graphic", "Patterned"}:
        return "Casual"
    if primary in {"Black", "Navy", "White", "Ivory", "Camel"}:
        return "Smart Casual"
    return "Casual"


def infer_style(
    primary: str, secondary: list[str], category: str, material: str, pattern: str, formality: str
) -> str:
    palette = {primary, *secondary}
    if pattern == "Graphic":
        return "Streetwear"
    if formality == "Gym":
        return "Athleisure"
    if material in {"Wool", "Silk", "Suede"} and palette <= {
        "Black",
        "White",
        "Ivory",
        "Gray",
        "Navy",
        "Brown",
        "Beige",
        "Camel",
    }:
        return "Quiet Luxury"
    if palette <= {"Black", "White", "Ivory", "Gray", "Navy", "Beige"}:
        return "Minimalist"
    if material == "Denim":
        return "Vintage"
    return "Smart Casual"


def normalize_openai_result(result: dict[str, Any]) -> dict[str, Any]:
    def nested_value(key: str, fallback: str = "") -> str:
        value = result.get(key, {})
        return str(value.get("value", fallback) if isinstance(value, dict) else value or fallback)

    def nested_confidence(key: str) -> float:
        value = result.get(key, {})
        if isinstance(value, dict):
            return safe_confidence(value.get("confidence", 0.0))
        return 0.0

    colors = result.get("colors", [])
    return {
        "visible_text": result.get("visible_text", [])
        if isinstance(result.get("visible_text", []), list)
        else [],
        "brand": {
            "value": nested_value("possible_brand", "Unknown"),
            "confidence": nested_confidence("possible_brand"),
            "evidence": str(result.get("possible_brand", {}).get("evidence", ""))
            if isinstance(result.get("possible_brand"), dict)
            else "",
        },
        "product_name": {
            "value": nested_value("product_name", "Unknown"),
            "confidence": nested_confidence("product_name"),
            "evidence": str(result.get("product_name", {}).get("evidence", ""))
            if isinstance(result.get("product_name"), dict)
            else "",
        },
        "category": nested_value("category", "Top"),
        "category_confidence": nested_confidence("category"),
        "colors": colors if isinstance(colors, list) else [],
        "pattern": nested_value("pattern", "Solid"),
        "pattern_confidence": nested_confidence("pattern"),
        "material": nested_value("material", "Unknown"),
        "material_confidence": nested_confidence("material"),
        "formality": nested_value("formality", "Smart Casual"),
        "formality_confidence": nested_confidence("formality"),
    }


def merge_openai_result(local: dict[str, Any], openai_result: dict[str, Any]) -> dict[str, Any]:
    merged = dict(local)
    attribute_confidences = dict(merged.get("attribute_confidences", {}))

    if openai_result.get("category_confidence", 0.0) > attribute_confidences.get("category", 0.0):
        merged["category"] = pick_known(
            openai_result.get("category"), CATEGORIES, merged["category"]
        )
        attribute_confidences["category"] = openai_result["category_confidence"]
    if openai_result.get("pattern_confidence", 0.0) > attribute_confidences.get("pattern", 0.0):
        merged["pattern"] = pick_known(openai_result.get("pattern"), PATTERNS, merged["pattern"])
        attribute_confidences["pattern"] = openai_result["pattern_confidence"]
    if openai_result.get("material_confidence", 0.0) > attribute_confidences.get("material", 0.0):
        merged["material"] = pick_known(
            openai_result.get("material"), MATERIALS, merged["material"]
        )
        attribute_confidences["material"] = openai_result["material_confidence"]
    if openai_result.get("formality_confidence", 0.0) > 0:
        merged["formality"] = pick_known(
            openai_result.get("formality"), FORMALITIES, merged["formality"]
        )
        attribute_confidences["formality"] = openai_result["formality_confidence"]

    merged["visible_text"] = openai_result.get("visible_text", [])
    merged["attribute_confidences"] = attribute_confidences
    merged["confidence"] = safe_confidence(
        mean([score for score in attribute_confidences.values() if score > 0] or [0])
    )
    merged["source"] = "openai_vision+local_color"
    return normalize_result(merged, source=merged["source"])


def normalize_result(result: dict[str, Any], source: str) -> dict[str, Any]:
    secondary = result.get("secondary_colors", [])
    if not isinstance(secondary, list):
        secondary = []
    all_detected = result.get("all_detected_colors", [])
    if not isinstance(all_detected, list):
        all_detected = []
    color_analysis = result.get("color_analysis", {})
    if not isinstance(color_analysis, dict):
        color_analysis = {}

    primary = pick_known(extract_value(result.get("primary_color")), COLORS, "Black")
    normalized_colors = [
        normalize_color_record(color) for color in all_detected if isinstance(color, dict)
    ]
    return {
        "category": pick_known(extract_value(result.get("category")), CATEGORIES, "Top"),
        "primary_color": primary,
        "secondary_colors": [
            pick_known(extract_value(color), COLORS, "Black") for color in secondary[:6]
        ],
        "all_detected_colors": normalized_colors,
        "color_analysis": color_analysis,
        "season": pick_known(extract_value(result.get("season")), SEASONS, "All Season"),
        "formality": pick_known(
            extract_value(result.get("formality")), FORMALITIES, "Smart Casual"
        ),
        "style": pick_known(extract_value(result.get("style")), AESTHETICS, "Minimalist"),
        "material": pick_known(extract_value(result.get("material")), MATERIALS, "Unknown"),
        "pattern": pick_known(extract_value(result.get("pattern")), PATTERNS, "Solid"),
        "confidence": safe_confidence(result.get("confidence", 0.0)),
        "attribute_confidences": result.get("attribute_confidences", {})
        if isinstance(result.get("attribute_confidences", {}), dict)
        else {},
        "confidence_evidence": result.get("confidence_evidence", [])
        if isinstance(result.get("confidence_evidence", []), list)
        else [],
        "visible_text": result.get("visible_text", [])
        if isinstance(result.get("visible_text", []), list)
        else [],
        "source": source,
    }


def normalize_color_record(color: dict[str, Any]) -> dict[str, Any]:
    name = pick_known(color.get("value"), COLORS, "Black")
    rgb = color.get("rgb", COLOR_PALETTE.get(name, (0, 0, 0)))
    if not isinstance(rgb, (list, tuple)) or len(rgb) != 3:
        rgb = COLOR_PALETTE.get(name, (0, 0, 0))
    percentage = safe_confidence(color.get("percentage", color.get("confidence", 0.0)))
    return {
        "value": name,
        "rgb": [int(max(0, min(255, float(channel)))) for channel in rgb],
        "percentage": percentage,
        "confidence": safe_confidence(color.get("confidence", percentage)),
    }


def extract_value(value: Any) -> Any:
    if isinstance(value, dict):
        return value.get("value")
    return value


def pick_known(value: Any, options: list[str], fallback: str) -> str:
    normalized = str(value or "").strip().lower().replace("-", " ").replace("_", " ")
    for option in options:
        if option.lower() == normalized:
            return option
    return fallback


def safe_confidence(value: Any) -> float:
    try:
        return round(max(0.0, min(1.0, float(value))), 2)
    except (TypeError, ValueError):
        return 0.0


def clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
