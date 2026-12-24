from __future__ import annotations

import heapq
import re
from collections import Counter
from itertools import product
from statistics import mean


CATEGORIES = ["Top", "Bottom", "Shoes", "Outerwear", "Accessory"]
REQUIRED_CATEGORIES = ["Top", "Bottom", "Shoes"]

COLORS = [
    "Black",
    "White",
    "Ivory",
    "Gray",
    "Navy",
    "Denim",
    "Brown",
    "Beige",
    "Camel",
    "Olive",
    "Red",
    "Burgundy",
    "Pink",
    "Orange",
    "Yellow",
    "Green",
    "Blue",
    "Purple",
    "Metallic",
    "Multicolor",
]

SEASONS = ["Spring", "Summer", "Fall", "Winter", "All Season"]
FORMALITIES = ["Gym", "Casual", "Smart Casual", "Business Casual", "Formal", "Party"]
AESTHETICS = [
    "Streetwear",
    "Minimalist",
    "Old Money",
    "Business Casual",
    "Smart Casual",
    "Scandinavian",
    "Athleisure",
    "Quiet Luxury",
    "Vintage",
    "Y2K",
]
MATERIALS = [
    "Unknown",
    "Cotton",
    "Denim",
    "Leather",
    "Wool",
    "Linen",
    "Silk",
    "Knit",
    "Nylon",
    "Polyester",
    "Suede",
    "Canvas",
]
PATTERNS = ["Solid", "Striped", "Plaid", "Graphic", "Floral", "Checkered", "Textured", "Patterned"]

NEUTRALS = {
    "Black",
    "White",
    "Ivory",
    "Gray",
    "Navy",
    "Denim",
    "Brown",
    "Beige",
    "Camel",
    "Olive",
    "Metallic",
}
WARM_COLORS = {"Red", "Burgundy", "Pink", "Orange", "Yellow", "Brown", "Beige", "Camel"}
COOL_COLORS = {"Green", "Blue", "Purple", "Navy", "Denim", "Gray", "Olive"}

COMPLEMENTS = {
    "Red": {"Green", "Olive"},
    "Burgundy": {"Olive", "Green"},
    "Pink": {"Green", "Blue", "Navy"},
    "Orange": {"Blue", "Navy", "Denim"},
    "Yellow": {"Purple", "Navy", "Gray"},
    "Green": {"Red", "Pink", "Burgundy"},
    "Blue": {"Orange", "Pink", "Camel"},
    "Purple": {"Yellow", "Camel"},
}

ANALOGOUS = {
    "Red": {"Pink", "Orange", "Burgundy"},
    "Burgundy": {"Red", "Pink", "Purple"},
    "Pink": {"Red", "Burgundy", "Purple"},
    "Orange": {"Red", "Yellow", "Brown", "Camel"},
    "Yellow": {"Orange", "Green", "Beige"},
    "Green": {"Yellow", "Blue", "Olive"},
    "Blue": {"Green", "Purple", "Navy", "Denim"},
    "Purple": {"Blue", "Pink", "Burgundy"},
}

FORMALITY_LEVELS = {
    "Gym": 0.0,
    "Casual": 1.0,
    "Smart Casual": 2.0,
    "Business Casual": 2.35,
    "Party": 2.55,
    "Formal": 3.0,
}

PROMPT_FORMALITY_HINTS = {
    "business casual": "Business Casual",
    "smart casual": "Smart Casual",
    "informal": "Casual",
    "running": "Gym",
    "gym": "Gym",
    "workout": "Gym",
    "run": "Gym",
    "casual": "Casual",
    "game": "Casual",
    "campus": "Casual",
    "streetwear": "Casual",
    "date": "Smart Casual",
    "dinner": "Smart Casual",
    "office": "Business Casual",
    "business": "Business Casual",
    "interview": "Business Casual",
    "internship": "Business Casual",
    "wedding": "Formal",
    "formal": "Formal",
    "night out": "Party",
    "party": "Party",
    "club": "Party",
}

PROMPT_STYLE_HINTS = {
    "streetwear": "Streetwear",
    "nyc": "Streetwear",
    "minimal": "Minimalist",
    "old money": "Old Money",
    "quiet luxury": "Quiet Luxury",
    "business": "Business Casual",
    "office": "Business Casual",
    "smart casual": "Smart Casual",
    "scandinavian": "Scandinavian",
    "gym": "Athleisure",
    "athleisure": "Athleisure",
    "vintage": "Vintage",
    "y2k": "Y2K",
}

PROMPT_SEASON_HINTS = {
    "summer": "Summer",
    "vacation": "Summer",
    "beach": "Summer",
    "spring": "Spring",
    "fall": "Fall",
    "autumn": "Fall",
    "winter": "Winter",
    "cold": "Winter",
}


def missing_required_categories(items: list[dict]) -> list[str]:
    present = {normalize(item.get("category", "")) for item in items}
    return [category for category in REQUIRED_CATEGORIES if normalize(category) not in present]


def wardrobe_counts(items: list[dict]) -> dict[str, int]:
    counts = Counter(canonical_category(item.get("category")) for item in items)
    return {category: counts.get(category, 0) for category in CATEGORIES}


def generate_outfits(
    items: list[dict],
    prompt: str = "",
    inspiration: dict | None = None,
    max_results: int = 8,
) -> list[dict]:
    profile = interpret_prompt(prompt)
    groups = group_by_category(items)
    if any(not groups[category] for category in REQUIRED_CATEGORIES):
        return []

    if max_results <= 0:
        return []
    # Each unique garment belongs to one category. Each combination occurs once.
    best = []
    order = 0
    optional_sets = build_optional_sets(groups["Outerwear"], groups["Accessory"], profile)

    for top, bottom, shoes in product(groups["Top"], groups["Bottom"], groups["Shoes"]):
        core_items = [top, bottom, shoes]
        for optional_items in optional_sets:
            outfit_items = core_items + list(optional_items)
            categories = [canonical_category(item.get("category")) for item in outfit_items]
            if len(categories) != len(set(categories)):
                continue

            score, scores = score_outfit(outfit_items, profile)
            # The earlier combination wins a tie, matching a stable descending sort.
            candidate = (score, -order, outfit_items, scores)
            order += 1
            if len(best) < max_results:
                heapq.heappush(best, candidate)
            elif candidate[:2] > best[0][:2]:
                heapq.heapreplace(best, candidate)

    return [
        {
            "fingerprint": "-".join(sorted(item["id"] for item in pieces)),
            "items": pieces,
            "score": score,
            "scores": scores,
            "title": outfit_title(pieces, profile),
            "explanation": explain_outfit(pieces, profile, score, inspiration, scores),
            "profile": profile,
        }
        for score, _, pieces, scores in sorted(best, reverse=True)
    ]


def group_by_category(items: list[dict]) -> dict[str, list[dict]]:
    groups = {category: [] for category in CATEGORIES}
    seen = set()
    for item in items:
        if item["id"] in seen:
            continue
        seen.add(item["id"])
        category = canonical_category(item.get("category"))
        if category in groups:
            groups[category].append(item)
    return groups


def build_optional_sets(
    outerwear: list[dict], accessories: list[dict], profile: dict
) -> list[tuple[dict, ...]]:
    optional_sets: list[tuple[dict, ...]] = [()]

    # Layering should feel intentional: outerwear is more useful in cooler seasons or polished occasions.
    if profile["season"] in {"Fall", "Winter", "All Season"} or profile["formality"] in {
        "Business Casual",
        "Formal",
        "Party",
    }:
        optional_sets.extend((item,) for item in outerwear)
    else:
        optional_sets.extend((item,) for item in outerwear[:2])

    optional_sets.extend((item,) for item in accessories)
    optional_sets.extend((outer, accessory) for outer in outerwear for accessory in accessories[:3])
    return optional_sets


def score_outfit(items: list[dict], profile: dict) -> tuple[int, dict[str, int]]:
    scores = {
        "color": round(color_harmony_score(items)),
        "style": round(style_consistency_score(items, profile)),
        "season": round(season_score(items, profile)),
        "formality": round(formality_score(items, profile)),
        "silhouette": round(silhouette_score(items)),
        "layering": round(layering_score(items, profile)),
        "aesthetic": round(aesthetic_match_score(items, profile)),
    }
    weighted_score = (
        scores["color"] * 0.22
        + scores["style"] * 0.18
        + scores["season"] * 0.15
        + scores["formality"] * 0.18
        + scores["silhouette"] * 0.10
        + scores["layering"] * 0.07
        + scores["aesthetic"] * 0.10
    )
    return round(weighted_score), scores


def color_harmony_score(items: list[dict]) -> float:
    colors = [
        canonical_color(item.get("primary_color", item.get("color")))
        for item in items
        if item.get("primary_color") or item.get("color")
    ]
    if len(colors) < 2:
        return 100.0
    return (
        mean(
            score_color_pair(first, second)
            for index, first in enumerate(colors)
            for second in colors[index + 1 :]
        )
        * 100
    )


def score_color_pair(first: str, second: str) -> float:
    if first == second:
        return 0.84 if first in NEUTRALS else 0.68
    if "Multicolor" in {first, second}:
        return 0.70
    if first in NEUTRALS and second in NEUTRALS:
        return 0.96
    if first in NEUTRALS or second in NEUTRALS:
        return 0.92
    if second in COMPLEMENTS.get(first, set()) or first in COMPLEMENTS.get(second, set()):
        return 0.88
    if second in ANALOGOUS.get(first, set()) or first in ANALOGOUS.get(second, set()):
        return 0.82
    if (first in WARM_COLORS and second in WARM_COLORS) or (
        first in COOL_COLORS and second in COOL_COLORS
    ):
        return 0.74
    return 0.5 + 0.08


def style_consistency_score(items: list[dict], profile: dict) -> float:
    styles = [canonical_style(item.get("style")) for item in items if item.get("style")]
    if not styles:
        return 70.0
    dominant_count = Counter(styles).most_common(1)[0][1]
    base = 50 + (dominant_count / len(styles)) * 50
    if profile["style"] in styles:
        base += 8
    return min(base, 100)


def season_score(items: list[dict], profile: dict) -> float:
    target = profile["season"]
    if target == "All Season":
        return 92.0
    matches = 0
    for item in items:
        item_season = canonical_season(item.get("season"))
        if item_season in {target, "All Season"}:
            matches += 1
    return (matches / len(items)) * 100 if items else 0.0


def formality_score(items: list[dict], profile: dict) -> float:
    target_level = FORMALITY_LEVELS.get(profile["formality"], 2.0)
    item_levels = [
        FORMALITY_LEVELS.get(canonical_formality(item.get("formality")), 2.0) for item in items
    ]
    if not item_levels:
        return 0.0
    average_distance = mean(abs(level - target_level) for level in item_levels)
    spread = max(item_levels) - min(item_levels)
    base = max(0.0, 1.0 - average_distance / 3.0) * 100
    if spread > 2:
        base *= 0.82
    elif spread > 1.25:
        base *= 0.92
    return base


def silhouette_score(items: list[dict]) -> float:
    categories = {canonical_category(item.get("category")) for item in items}
    has_structure = any(
        canonical_material(item.get("material")) in {"Denim", "Leather", "Wool"} for item in items
    )
    has_softness = any(
        canonical_material(item.get("material")) in {"Cotton", "Linen", "Knit", "Silk"}
        for item in items
    )
    score = 78.0
    if {"Top", "Bottom", "Shoes"}.issubset(categories):
        score += 10
    if has_structure and has_softness:
        score += 7
    if "Outerwear" in categories:
        score += 5
    return min(score, 100)


def layering_score(items: list[dict], profile: dict) -> float:
    categories = {canonical_category(item.get("category")) for item in items}
    if "Outerwear" in categories:
        return 100.0 if profile["season"] in {"Fall", "Winter", "All Season"} else 84.0
    if profile["season"] in {"Fall", "Winter"}:
        return 60.0
    if "Accessory" in categories:
        return 82.0
    return 74.0


def aesthetic_match_score(items: list[dict], profile: dict) -> float:
    target = profile["style"]
    styles = [canonical_style(item.get("style")) for item in items if item.get("style")]
    colors = {canonical_color(item.get("primary_color", item.get("color"))) for item in items}
    if target in styles:
        return 94.0
    if (
        target in {"Minimalist", "Quiet Luxury", "Old Money", "Scandinavian"}
        and len(colors - NEUTRALS) <= 1
    ):
        return 90.0
    if target == "Streetwear" and any(
        canonical_pattern(item.get("pattern")) in {"Graphic", "Patterned"} for item in items
    ):
        return 88.0
    if target == "Athleisure" and any(
        canonical_formality(item.get("formality")) == "Gym" for item in items
    ):
        return 86.0
    return 72.0


def interpret_prompt(prompt: str) -> dict:
    text = normalize(prompt)
    formality = "Smart Casual"
    style = "Minimalist"
    season = "All Season"

    for hint, value in PROMPT_FORMALITY_HINTS.items():
        if re.search(rf"\b{re.escape(hint)}\b", text):
            formality = value
            break
    for hint, value in PROMPT_STYLE_HINTS.items():
        if re.search(rf"\b{re.escape(hint)}\b", text):
            style = value
            break
    for hint, value in PROMPT_SEASON_HINTS.items():
        if re.search(rf"\b{re.escape(hint)}\b", text):
            season = value
            break

    return {
        "prompt": prompt.strip() or "Everyday polished dressing",
        "formality": formality,
        "style": style,
        "season": season,
    }


def outfit_title(items: list[dict], profile: dict) -> str:
    main_color = canonical_color(items[0].get("primary_color", items[0].get("color")))
    style = profile["style"]
    occasion = profile["prompt"].split(",")[0][:34]
    return f"{main_color} {style} for {occasion}"


def explain_outfit(
    items: list[dict],
    profile: dict,
    score: int,
    inspiration: dict | None = None,
    scores: dict | None = None,
) -> str:
    scores = scores or score_outfit(items, profile)[1]
    top = first_by_category(items, "Top")
    bottom = first_by_category(items, "Bottom")
    shoes = first_by_category(items, "Shoes")
    optional = [
        item
        for item in items
        if canonical_category(item.get("category")) in {"Outerwear", "Accessory"}
    ]
    color_story = ", ".join(
        sorted({canonical_color(item.get("primary_color", item.get("color"))) for item in items})
    )
    occasion = profile["prompt"]

    sentence = (
        f"This look pairs {describe_item(top)} with {describe_item(bottom)} and {describe_item(shoes)}. "
        f"For {occasion}, the {color_story.lower()} palette scores {scores['color']}/100. "
        f"Formality fit is {scores['formality']}/100 and season fit is {scores['season']}/100. "
        f"Overall score across seven factors is {score}/100."
    )
    if optional:
        sentence += " " + " ".join(
            f"The {describe_item(item)} adds polish and layering depth." for item in optional
        )
    if inspiration and inspiration.get("suggestions"):
        sentence += f" Styling cue: {inspiration['suggestions'][0]}."
    return sentence


def describe_item(item: dict | None) -> str:
    if not item:
        return "a wardrobe piece"
    color = canonical_color(item.get("primary_color", item.get("color")))
    category = canonical_category(item.get("category"))
    material = canonical_material(item.get("material"))
    if category == "Shoes":
        if material != "Unknown":
            return f"a pair of {color.lower()} {material.lower()} shoes"
        return f"a pair of {color.lower()} shoes"
    article = "an" if color[0].lower() in {"a", "e", "i", "o", "u"} else "a"
    noun = category.lower()
    if material != "Unknown":
        return f"{article} {color.lower()} {material.lower()} {noun}"
    return f"{article} {color.lower()} {noun}"


def first_by_category(items: list[dict], category: str) -> dict | None:
    for item in items:
        if canonical_category(item.get("category")) == category:
            return item
    return None


def generate_style_insights(items: list[dict]) -> list[str]:
    if not items:
        return [
            "Add a few wardrobe items to unlock personalized style insights.",
            "Start with one top, one bottom, and one pair of shoes so ClosetAI can generate complete outfits.",
        ]

    insights = []
    colors = [canonical_color(item.get("primary_color", item.get("color"))) for item in items]
    color_counts = Counter(colors)
    neutral_count = sum(count for color, count in color_counts.items() if color in NEUTRALS)
    if neutral_count / len(items) >= 3 / 5:
        insights.append(
            "You own mostly neutral colors, which gives ClosetAI a strong foundation for polished outfits."
        )
    else:
        insights.append(
            "Your wardrobe has expressive color range; add one or two neutrals to make styling easier."
        )

    counts = wardrobe_counts(items)
    if counts.get("Shoes", 0) < 2:
        insights.append(
            "Your wardrobe could benefit from more footwear variety, especially one casual pair and one polished pair."
        )
    if counts.get("Outerwear", 0) == 0:
        insights.append(
            "You could benefit from more layering pieces for fall, winter, and elevated evening outfits."
        )
    if counts.get("Accessory", 0) < 2:
        insights.append(
            "Accessories are light right now; a belt, watch, cap, or bag would help outfits feel intentional."
        )

    formalities = Counter(canonical_formality(item.get("formality")) for item in items)
    if formalities.get("Smart Casual", 0) + formalities.get("Business Casual", 0) >= max(
        2, len(items) // 3
    ):
        insights.append(
            "You have strong smart-casual coverage for dinner dates, office days, and polished daily wear."
        )
    if formalities.get("Gym", 0) == 0:
        insights.append(
            "If activewear matters to you, add gym pieces so ClosetAI can separate workout looks from daily outfits."
        )

    styles = Counter(canonical_style(item.get("style")) for item in items)
    dominant_style, dominant_count = styles.most_common(1)[0]
    insights.append(
        f"Your dominant aesthetic is {dominant_style}, appearing across {dominant_count} item(s)."
    )
    return insights[:6]


def canonical_category(value: str | None) -> str:
    return pick_known(value, CATEGORIES, "Top")


def canonical_color(value: str | None) -> str:
    return pick_known(value, COLORS, "Black")


def canonical_season(value: str | None) -> str:
    return pick_known(value, SEASONS, "All Season")


def canonical_formality(value: str | None) -> str:
    return pick_known(value, FORMALITIES, "Smart Casual")


def canonical_style(value: str | None) -> str:
    return pick_known(value, AESTHETICS, "Minimalist")


def canonical_material(value: str | None) -> str:
    return pick_known(value, MATERIALS, "Unknown")


def canonical_pattern(value: str | None) -> str:
    return pick_known(value, PATTERNS, "Solid")


def pick_known(value: str | None, options: list[str], fallback: str) -> str:
    normalized = normalize(value or "")
    for option in options:
        if normalize(option) == normalized:
            return option
    return fallback


def normalize(value: str) -> str:
    return str(value).strip().lower().replace("_", " ").replace("-", " ")
