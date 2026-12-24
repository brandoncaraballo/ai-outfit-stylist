from __future__ import annotations

from storage import read_records, write_records
import re
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from stylist import (
    AESTHETICS,
    CATEGORIES,
    COLORS,
    FORMALITIES,
    MATERIALS,
    PATTERNS,
    SEASONS,
)


BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "wardrobe_images"
DATA_FILE = BASE_DIR / "wardrobe.json"


def ensure_storage() -> None:
    """Create local storage files and folders if they do not already exist."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        save_wardrobe([])


def load_wardrobe() -> list[dict[str, Any]]:
    """Load wardrobe metadata, cleaning old records into the current schema."""
    ensure_storage()
    return [clean_item(row) for row in read_records(DATA_FILE)]


def save_wardrobe(items: list[dict[str, Any]]) -> None:
    write_records(DATA_FILE, items)


def save_uploaded_item(
    image_bytes: bytes,
    original_filename: str,
    attributes: dict[str, Any],
    notes: str = "",
) -> dict[str, Any]:
    """Save a confirmed wardrobe item image plus reviewed metadata."""
    ensure_storage()
    item_id = uuid.uuid4().hex
    image_filename = f"{item_id}_{safe_filename(Path(original_filename).stem)}.jpg"
    image_path = IMAGE_DIR / image_filename

    try:
        image = Image.open(BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("That file does not look like a supported image.") from exc

    image = convert_to_rgb(image)
    image.thumbnail((1800, 1800))
    image.save(image_path, format="JPEG", quality=92, optimize=True)

    item = clean_item(
        {
            "id": item_id,
            **attributes,
            "notes": notes.strip(),
            "image_path": str(image_path.relative_to(BASE_DIR)),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "original_filename": original_filename,
        }
    )

    items = load_wardrobe()
    items.append(item)
    save_wardrobe(items)
    return item


def delete_item(item_id: str) -> bool:
    """Delete wardrobe metadata and its local image file."""
    items = load_wardrobe()
    remaining = []
    deleted = None

    for item in items:
        if item.get("id") == item_id:
            deleted = item
        else:
            remaining.append(item)

    if deleted is None:
        return False

    image_path = resolve_image_path(deleted)
    save_wardrobe(remaining)
    if image_path.is_file():
        image_path.unlink()
    return True


def resolve_image_path(item: dict[str, Any]) -> Path:
    image_path = Path(item.get("image_path", ""))
    path = (BASE_DIR / image_path).resolve()
    if IMAGE_DIR.is_symlink() or path.parent != IMAGE_DIR.resolve():
        raise ValueError("Image must be inside wardrobe_images.")
    return path


def clean_item(item: dict[str, Any]) -> dict[str, Any]:
    """Normalize current and legacy item records into one predictable schema."""
    legacy_color = item.get("color")
    primary_color = pick_known(item.get("primary_color", legacy_color), COLORS, "Black")
    secondary_colors = item.get("secondary_colors", [])
    if not isinstance(secondary_colors, list):
        secondary_colors = []
    all_detected_colors = item.get("all_detected_colors", [])
    if not isinstance(all_detected_colors, list):
        all_detected_colors = []
    confidence_evidence = item.get("confidence_evidence", [])
    if not isinstance(confidence_evidence, list):
        confidence_evidence = []
    attribute_confidences = item.get("attribute_confidences", {})
    if not isinstance(attribute_confidences, dict):
        attribute_confidences = {}
    possible_brand_matches = item.get("possible_brand_matches", [])
    if not isinstance(possible_brand_matches, list):
        possible_brand_matches = []
    brand_visible_text = item.get("brand_visible_text", [])
    if not isinstance(brand_visible_text, list):
        brand_visible_text = []

    return {
        "id": str(item.get("id", uuid.uuid4().hex)),
        "category": pick_known(item.get("category"), CATEGORIES, "Top"),
        "primary_color": primary_color,
        "secondary_colors": [pick_known(color, COLORS, "Black") for color in secondary_colors[:4]],
        "all_detected_colors": [
            clean_color_record(color) for color in all_detected_colors if isinstance(color, dict)
        ],
        "color_analysis": item.get("color_analysis", {})
        if isinstance(item.get("color_analysis", {}), dict)
        else {},
        "season": pick_known(item.get("season"), SEASONS, "All Season"),
        "formality": pick_known(item.get("formality"), FORMALITIES, "Smart Casual"),
        "style": pick_known(item.get("style"), AESTHETICS, "Minimalist"),
        "material": pick_known(item.get("material"), MATERIALS, "Unknown"),
        "pattern": pick_known(item.get("pattern"), PATTERNS, "Solid"),
        "brand": str(item.get("brand", "Unknown") or "Unknown"),
        "brand_confidence": safe_float(item.get("brand_confidence", 0.0)),
        "product_name": str(item.get("product_name", "Unknown") or "Unknown"),
        "product_confidence": safe_float(item.get("product_confidence", 0.0)),
        "brand_search_matches": item.get("brand_search_matches", [])
        if isinstance(item.get("brand_search_matches", []), list)
        else [],
        "brand_visible_text": [str(value) for value in brand_visible_text],
        "possible_brand_matches": possible_brand_matches,
        "brand_notes": str(item.get("brand_notes", "")),
        "confidence": safe_float(item.get("confidence", 0.0)),
        "attribute_confidences": {
            str(key): safe_float(value) for key, value in attribute_confidences.items()
        },
        "confidence_evidence": [str(value) for value in confidence_evidence],
        "analysis_source": str(item.get("analysis_source", item.get("source", "manual"))),
        "notes": str(item.get("notes", "")),
        "image_path": str(item.get("image_path", "")),
        "created_at": str(item.get("created_at", "")),
        "original_filename": str(item.get("original_filename", "")),
    }


def convert_to_rgb(image: Image.Image) -> Image.Image:
    """Convert transparent or palette images into JPEG-safe RGB."""
    if image.mode in ("RGBA", "LA"):
        background = Image.new("RGB", image.size, "#F6F0E8")
        alpha = image.getchannel("A")
        background.paste(image.convert("RGBA"), mask=alpha)
        return background
    if image.mode == "P":
        return image.convert("RGBA").convert("RGB")
    return image.convert("RGB")


def safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-").lower()
    return cleaned or "clothing-item"


def clean_color_record(color: dict[str, Any]) -> dict[str, Any]:
    name = pick_known(color.get("value"), COLORS, "Black")
    rgb = color.get("rgb", [0, 0, 0])
    if not isinstance(rgb, list) or len(rgb) != 3:
        rgb = [0, 0, 0]
    return {
        "value": name,
        "rgb": [safe_channel(channel) for channel in rgb],
        "percentage": safe_float(color.get("percentage", 0.0)),
        "confidence": safe_float(color.get("confidence", color.get("percentage", 0.0))),
    }


def safe_channel(value: Any) -> int:
    try:
        return int(max(0, min(255, float(value))))
    except (TypeError, ValueError):
        return 0


def pick_known(value: Any, options: list[str], fallback: str) -> str:
    normalized = normalize(value)
    for option in options:
        if normalize(option) == normalized:
            return option
    return fallback


def normalize(value: Any) -> str:
    return str(value or "").strip().lower().replace("_", " ").replace("-", " ")


def safe_float(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
