from __future__ import annotations

from storage import read_records, write_records
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "saved_outfits.json"


def ensure_storage() -> None:
    if not DATA_FILE.exists():
        save_saved_outfits([])


def load_saved_outfits() -> list[dict[str, Any]]:
    ensure_storage()
    return [clean_saved_outfit(row) for row in read_records(DATA_FILE)]


def save_saved_outfits(outfits: list[dict[str, Any]]) -> None:
    write_records(DATA_FILE, outfits)


def save_outfit(outfit: dict[str, Any], prompt: str) -> dict[str, Any]:
    saved = clean_saved_outfit(
        {
            "id": uuid.uuid4().hex,
            "title": outfit.get("title", "Saved ClosetAI Look"),
            "prompt": prompt.strip(),
            "score": outfit.get("score", 0),
            "scores": outfit.get("scores", {}),
            "explanation": outfit.get("explanation", ""),
            "item_ids": [item.get("id") for item in outfit.get("items", []) if item.get("id")],
            "item_snapshots": [
                {
                    "id": item.get("id"),
                    "category": item.get("category"),
                    "primary_color": item.get("primary_color"),
                    "style": item.get("style"),
                    "image_path": item.get("image_path"),
                }
                for item in outfit.get("items", [])
            ],
            "favorite": False,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    outfits = load_saved_outfits()
    outfits.insert(0, saved)
    save_saved_outfits(outfits)
    return saved


def toggle_favorite(outfit_id: str) -> bool:
    outfits = load_saved_outfits()
    changed = False
    for outfit in outfits:
        if outfit.get("id") == outfit_id:
            outfit["favorite"] = not outfit.get("favorite", False)
            changed = True
            break
    if changed:
        save_saved_outfits(outfits)
    return changed


def delete_saved_outfit(outfit_id: str) -> bool:
    outfits = load_saved_outfits()
    remaining = [outfit for outfit in outfits if outfit.get("id") != outfit_id]
    if len(remaining) == len(outfits):
        return False
    save_saved_outfits(remaining)
    return True


def clean_saved_outfit(outfit: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(outfit.get("id", uuid.uuid4().hex)),
        "title": str(outfit.get("title", "Saved ClosetAI Look")),
        "prompt": str(outfit.get("prompt", "")),
        "score": int(outfit.get("score", 0) or 0),
        "scores": outfit.get("scores", {}) if isinstance(outfit.get("scores", {}), dict) else {},
        "explanation": str(outfit.get("explanation", "")),
        "item_ids": [str(item_id) for item_id in outfit.get("item_ids", []) if item_id],
        "item_snapshots": outfit.get("item_snapshots", [])
        if isinstance(outfit.get("item_snapshots", []), list)
        else [],
        "favorite": bool(outfit.get("favorite", False)),
        "created_at": str(outfit.get("created_at", "")),
    }
