from __future__ import annotations

import os
from pathlib import Path
from collections import Counter

from dotenv import load_dotenv


load_dotenv(Path(__file__).with_name(".env"))


def api_key_available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def get_style_inspiration(
    prompt: str, wardrobe_items: list[dict], *, allow_cloud: bool = False
) -> dict:
    """Return current-style inspiration when possible, otherwise local guidance."""
    if allow_cloud and api_key_available():
        researched = openai_style_research(prompt, wardrobe_items)
        if researched:
            return researched
    return local_style_recommendations(prompt, wardrobe_items)


def openai_style_research(prompt: str, wardrobe_items: list[dict]) -> dict | None:
    """Optional OpenAI web-search hook; errors fall back to local recommendations."""
    try:
        from openai import OpenAI

        client = OpenAI()
        wardrobe_summary = summarize_wardrobe(wardrobe_items)
        response = client.responses.create(
            model=os.environ.get("OPENAI_RESEARCH_MODEL", "gpt-5.5"),
            tools=[{"type": "web_search"}],
            input=(
                "Research current fashion inspiration for this dressing prompt and wardrobe. "
                "Return a short summary plus concise styling suggestions. "
                f"Prompt: {prompt or 'polished everyday outfit'}. "
                f"Wardrobe: {wardrobe_summary}."
            ),
        )
        text = response.output_text.strip()
        if not text:
            return None
        suggestions = [line.strip("- ").strip() for line in text.splitlines() if line.strip()][:5]
        return {
            "source": "openai_web_search",
            "summary": suggestions[0] if suggestions else text[:240],
            "suggestions": suggestions[1:5] if len(suggestions) > 1 else [text[:180]],
        }
    except Exception:
        return None


def local_style_recommendations(prompt: str, wardrobe_items: list[dict]) -> dict:
    text = (prompt or "").lower()
    color_counts = Counter(item.get("primary_color", "Neutral") for item in wardrobe_items)
    dominant_colors = [color for color, _ in color_counts.most_common(3)]

    if "interview" in text or "office" in text or "business" in text:
        summary = "Aim for a restrained palette, structured layers, and clean footwear."
        suggestions = [
            "Choose navy, black, gray, camel, or white as the base.",
            "Favor solid pieces and avoid loud graphics.",
            "Use outerwear or accessories to add structure.",
            "Keep shoes polished and low-contrast.",
        ]
    elif "streetwear" in text or "game" in text or "match" in text:
        summary = "Lean into relaxed proportions, a strong sneaker moment, and one statement color."
        suggestions = [
            "Anchor the outfit with denim, black, white, or gray.",
            "Let one logo, graphic, or team color carry the energy.",
            "Balance volume with cleaner shoes or a simple top.",
            "Accessories can make the look feel intentional.",
        ]
    elif "date" in text or "dinner" in text or "night" in text:
        summary = "Build a polished smart-casual look with soft contrast and texture."
        suggestions = [
            "Use neutrals with one richer shade like navy, burgundy, brown, or olive.",
            "Prioritize fit and texture over loud pattern.",
            "Add outerwear if it makes the silhouette cleaner.",
            "Keep footwear elevated but comfortable.",
        ]
    elif "summer" in text or "vacation" in text:
        summary = "Keep the outfit breathable, lighter in color, and easy to move in."
        suggestions = [
            "Choose white, ivory, beige, blue, or lighter denim.",
            "Linen, cotton, and canvas feel natural for warm weather.",
            "Avoid heavy winter layers unless the evening is cool.",
            "A simple accessory can make vacation outfits feel finished.",
        ]
    else:
        summary = (
            "ClosetAI will prioritize versatile, cohesive outfits with premium neutral balance."
        )
        suggestions = [
            "Start with your cleanest top-bottom-shoe combination.",
            "Use accessories for polish instead of clutter.",
            "Match formality across all pieces.",
            "Let color harmony do most of the work.",
        ]

    if dominant_colors:
        suggestions.append(
            f"Your current wardrobe leans toward {', '.join(dominant_colors).lower()}, so ClosetAI will use that as the base palette."
        )

    return {"source": "local", "summary": summary, "suggestions": suggestions}


def summarize_wardrobe(items: list[dict]) -> str:
    parts = []
    for item in items[:40]:
        parts.append(
            f"{item.get('primary_color', 'neutral')} {item.get('category', 'item')} "
            f"({item.get('style', 'style unknown')}, {item.get('formality', 'formality unknown')})"
        )
    return "; ".join(parts) or "empty wardrobe"


get_style_inspiration.api_key_available = api_key_available
