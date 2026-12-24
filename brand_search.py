from __future__ import annotations

import base64
import json
import os
import re
import urllib.parse
import urllib.request
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytesseract
from dotenv import load_dotenv
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

from vision import read_image_bytes


load_dotenv(Path(__file__).with_name(".env"))

UNKNOWN = "Unknown"
DETECTED_BRAND_THRESHOLD = 3 / 4

BRAND_ALIASES = {
    "adidas": "Adidas",
    "all saints": "AllSaints",
    "allsaints": "AllSaints",
    "aritzia": "Aritzia",
    "balenciaga": "Balenciaga",
    "burberry": "Burberry",
    "carhartt": "Carhartt",
    "champion": "Champion",
    "cos": "COS",
    "essentials": "Fear of God Essentials",
    "fear of god": "Fear of God",
    "gap": "Gap",
    "g star": "G-Star",
    "g-star": "G-Star",
    "gstar": "G-Star",
    "gucci": "Gucci",
    "h m": "H&M",
    "h&m": "H&M",
    "hm": "H&M",
    "j crew": "J.Crew",
    "j.crew": "J.Crew",
    "jordan": "Jordan",
    "lululemon": "Lululemon",
    "new era": "New Era",
    "nike": "Nike",
    "north face": "The North Face",
    "patagonia": "Patagonia",
    "polo": "Polo Ralph Lauren",
    "prada": "Prada",
    "ralph lauren": "Ralph Lauren",
    "skims": "SKIMS",
    "sp5der": "Sp5der",
    "stussy": "Stussy",
    "supreme": "Supreme",
    "uniqlo": "Uniqlo",
    "yeezy": "Yeezy",
    "zara": "Zara",
}

JUNK_WORDS = {
    "the",
    "and",
    "with",
    "from",
    "size",
    "made",
    "wash",
    "care",
    "cotton",
    "polyester",
    "machine",
    "cold",
    "style",
    "shirt",
    "hoodie",
    "pants",
    "jacket",
}


def analyze_brand_product(
    image_source: bytes | str | Path,
    filename: str = "",
    garment_analysis: dict[str, Any] | None = None,
    include_search: bool = False,
    allow_cloud: bool = False,
) -> dict[str, Any]:
    """Identify brand/product from OCR first, optional OpenAI vision second, and web matches last."""
    image_bytes = read_image_bytes(image_source)
    ocr_debug = extract_visible_text_debug(image_bytes)
    result = result_from_ocr(ocr_debug, filename)

    if allow_cloud and os.environ.get("OPENAI_API_KEY"):
        vision_result = analyze_with_openai(image_bytes, "garment", garment_analysis)
        if vision_result:
            result = merge_vision_brand_result(result, vision_result)

    if include_search and should_search(result):
        query = build_search_query(result, garment_analysis)
        matches = search_web(query, result, garment_analysis)
        result["search_matches"] = matches
        result = apply_search_confidence(result, matches)
        result["search_query"] = query
    elif include_search:
        result["notes"] = (
            result.get("notes")
            or "Search skipped because OCR did not find useful visible brand or graphic text."
        )

    return normalize_brand_result(result)


def extract_visible_text(image_path: bytes | str | Path) -> list[str]:
    """Return cleaned OCR text candidates from the uploaded garment image."""
    return extract_visible_text_debug(image_path)["cleaned_text_candidates"]


def extract_visible_text_debug(image_source: bytes | str | Path) -> dict[str, Any]:
    image = open_ocr_image(image_source)
    variants = preprocess_for_ocr(image)
    raw_text: list[str] = []
    weighted_candidates: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"text": "", "scores": [], "sources": set()}
    )
    error = ""

    for variant_name, variant in variants:
        for page_segmentation in ("6", "11"):
            try:
                data = pytesseract.image_to_data(
                    variant,
                    config=f"--oem 3 --psm {page_segmentation}",
                    output_type=pytesseract.Output.DICT,
                )
                collect_ocr_data(data, variant_name, weighted_candidates)
                text = pytesseract.image_to_string(
                    variant, config=f"--oem 3 --psm {page_segmentation}"
                )
                if text.strip():
                    raw_text.append(text.strip())
            except pytesseract.TesseractNotFoundError:
                error = "Tesseract OCR is not installed or not on PATH."
                break
            except Exception as exc:
                error = f"OCR failed for one preprocessing pass: {exc}"
        if error == "Tesseract OCR is not installed or not on PATH.":
            break

    full_text_candidates = candidates_from_full_text(raw_text)
    for candidate in full_text_candidates:
        normalized = normalize_text(candidate)
        if normalized:
            weighted_candidates[normalized]["text"] = candidate
            weighted_candidates[normalized]["scores"].append(0.0)
            weighted_candidates[normalized]["sources"].add("full_text")

    cleaned = []
    for normalized, data in weighted_candidates.items():
        text = clean_candidate(data["text"] or normalized)
        if is_useful_text(text):
            scores = [score for score in data["scores"] if score >= 0]
            average_score = sum(scores) / len(scores) if scores else 0.0
            cleaned.append(
                {
                    "text": text,
                    "normalized": normalize_text(text),
                    "ocr_confidence": round(max(0.0, min(100.0, average_score)) / 100, 3),
                    "sources": sorted(data["sources"]),
                }
            )

    cleaned = sorted(
        cleaned, key=lambda item: (item["ocr_confidence"], len(item["text"])), reverse=True
    )
    brand_matches = match_known_brands(cleaned)
    return {
        "raw_text": raw_text,
        "cleaned_candidates": cleaned,
        "cleaned_text_candidates": [candidate["text"] for candidate in cleaned],
        "possible_brand_matches": brand_matches,
        "error": error,
        "confidence_explanation": explain_brand_confidence(brand_matches, cleaned, error),
    }


def open_ocr_image(image_source: bytes | str | Path) -> Image.Image:
    try:
        if isinstance(image_source, bytes):
            image = Image.open(BytesIO(image_source))
        else:
            image = Image.open(image_source)
        return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Unable to read image for OCR.") from exc


def preprocess_for_ocr(image: Image.Image) -> list[tuple[str, Image.Image]]:
    image.thumbnail((1600, 1600))
    rgb = image.convert("RGB")
    gray = ImageOps.grayscale(rgb)
    enlarged = gray.resize((gray.width * 2, gray.height * 2))
    sharpened = enlarged.filter(ImageFilter.SHARPEN).filter(ImageFilter.SHARPEN)
    gray_array = np.asarray(enlarged)
    _, otsu = cv2.threshold(gray_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        gray_array, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
    )
    inverted = cv2.bitwise_not(otsu)
    return [
        ("grayscale", gray),
        ("enlarged", enlarged),
        ("sharpened", sharpened),
        ("threshold", Image.fromarray(otsu)),
        ("adaptive_threshold", Image.fromarray(adaptive)),
        ("inverted_threshold", Image.fromarray(inverted)),
    ]


def collect_ocr_data(
    data: dict[str, list[Any]], source: str, weighted_candidates: dict[str, dict[str, Any]]
) -> None:
    words = []
    for text, confidence in zip(data.get("text", []), data.get("conf", [])):
        cleaned = clean_candidate(str(text))
        if not is_useful_text(cleaned):
            continue
        try:
            score = float(confidence)
        except (TypeError, ValueError):
            score = 0.0
        words.append((cleaned, score))
        add_candidate(cleaned, score, source, weighted_candidates)

    for size in (2, 3):
        for index in range(0, max(0, len(words) - size + 1)):
            phrase_words = words[index : index + size]
            phrase = " ".join(word for word, _ in phrase_words)
            phrase_score = mean_score([score for _, score in phrase_words])
            add_candidate(phrase, phrase_score, source, weighted_candidates)


def add_candidate(
    text: str, score: float, source: str, weighted_candidates: dict[str, dict[str, Any]]
) -> None:
    normalized = normalize_text(text)
    if not normalized:
        return
    weighted_candidates[normalized]["text"] = text
    weighted_candidates[normalized]["scores"].append(score)
    weighted_candidates[normalized]["sources"].add(source)


def candidates_from_full_text(raw_text: list[str]) -> list[str]:
    candidates: list[str] = []
    for block in raw_text:
        lines = [clean_candidate(line) for line in block.splitlines()]
        candidates.extend(line for line in lines if is_useful_text(line))
        tokens = [clean_candidate(token) for token in re.split(r"\s+", " ".join(lines))]
        tokens = [token for token in tokens if is_useful_text(token)]
        for size in (2, 3):
            candidates.extend(
                " ".join(tokens[index : index + size])
                for index in range(0, max(0, len(tokens) - size + 1))
            )
    return candidates


def result_from_ocr(ocr_debug: dict[str, Any], filename: str) -> dict[str, Any]:
    brand_matches = ocr_debug.get("possible_brand_matches", [])
    visible_text = ocr_debug.get("cleaned_text_candidates", [])
    notes = []
    if ocr_debug.get("error"):
        notes.append(ocr_debug["error"])

    if brand_matches:
        best = brand_matches[0]
        notes.append(f"Brand evidence: {best['evidence']}")
        brand = {
            "value": best["brand"],
            "confidence": best["confidence"],
            "evidence": best["evidence"],
        }
    else:
        brand = {"value": UNKNOWN, "confidence": 0.0, "evidence": ""}
        if visible_text:
            notes.append(
                "OCR found text, but it did not match a known brand. Is this the brand or graphic text?"
            )
        else:
            notes.append("No readable brand text, logo text, or tag text was found.")

    return {
        "brand": brand,
        "product_name": {"value": UNKNOWN, "confidence": 0.0, "evidence": ""},
        "search_matches": [],
        "visible_text": visible_text,
        "ocr_debug": ocr_debug,
        "possible_brand_matches": brand_matches,
        "notes": " ".join(note for note in notes if note),
        "confidence_explanation": ocr_debug.get("confidence_explanation", ""),
    }


def analyze_with_openai(
    image_bytes: bytes, filename: str, garment_analysis: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Ask vision AI for visible evidence. OCR still wins when it finds an exact text match."""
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
                        {
                            "type": "input_text",
                            "text": f"{prompt}\n\nFilename: {filename}. Garment analysis: {garment_analysis or {}}.",
                        },
                        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"},
                    ],
                }
            ],
        )
        return normalize_vision_brand_result(json.loads(response.output_text))
    except Exception:
        return None


def merge_vision_brand_result(
    ocr_result: dict[str, Any], vision_result: dict[str, Any]
) -> dict[str, Any]:
    merged = dict(ocr_result)
    current_brand = merged.get("brand", {})
    vision_brand = vision_result.get("brand", {})
    if current_brand.get("value") == UNKNOWN and vision_brand.get("value") != UNKNOWN:
        merged["brand"] = vision_brand
    elif vision_brand.get("confidence", 0.0) > current_brand.get(
        "confidence", 0.0
    ) and has_visible_evidence(vision_brand):
        merged["brand"] = vision_brand

    current_product = merged.get("product_name", {})
    vision_product = vision_result.get("product_name", {})
    if vision_product.get("value") != UNKNOWN and vision_product.get(
        "confidence", 0.0
    ) > current_product.get("confidence", 0.0):
        merged["product_name"] = vision_product

    merged["visible_text"] = merge_unique(
        merged.get("visible_text", []), vision_result.get("visible_text", [])
    )
    notes = [merged.get("notes", ""), vision_result.get("notes", "")]
    merged["notes"] = " ".join(note for note in notes if note)
    merged["confidence_explanation"] = " ".join(
        part
        for part in [
            merged.get("confidence_explanation", ""),
            vision_result.get("confidence_explanation", ""),
        ]
        if part
    )
    return merged


def build_search_query(result: dict[str, Any], garment_analysis: dict[str, Any] | None) -> str:
    visible_text = [text for text in result.get("visible_text", []) if is_useful_text(text)]
    brand = result.get("brand", {}).get("value", "")
    category = (garment_analysis or {}).get("category", "")
    primary = (garment_analysis or {}).get("primary_color", "")
    secondary = (garment_analysis or {}).get("secondary_colors", [])
    color_words = [primary, *(secondary if isinstance(secondary, list) else [])]
    color_text = " ".join(color for color in color_words if color and color != UNKNOWN).lower()

    query_parts = []
    if visible_text:
        query_parts.append(" ".join(visible_text[:3]))
    if brand and brand != UNKNOWN and brand.lower() not in " ".join(query_parts).lower():
        query_parts.append(brand)
    if color_text:
        query_parts.append(color_text)
    if category and category != UNKNOWN:
        query_parts.append(category.lower())
    if visible_text or brand not in {"", UNKNOWN}:
        query_parts.append("logo")
    return " ".join(query_parts).strip()


def should_search(result: dict[str, Any]) -> bool:
    visible_text = result.get("visible_text", [])
    brand = result.get("brand", {})
    product = result.get("product_name", {})
    return (
        bool(visible_text)
        or brand.get("value") not in {"", UNKNOWN}
        or product.get("value") not in {"", UNKNOWN}
    )


def search_web(
    query: str, result: dict[str, Any], garment_analysis: dict[str, Any] | None
) -> list[dict[str, Any]]:
    if not query:
        return []
    if os.environ.get("TAVILY_API_KEY"):
        return tavily_search(query, result, garment_analysis)
    if os.environ.get("SERPAPI_API_KEY"):
        return serpapi_search(query, result, garment_analysis)
    if os.environ.get("BRAVE_SEARCH_API_KEY"):
        return brave_search(query, result, garment_analysis)
    return []


def tavily_search(
    query: str, result: dict[str, Any], garment_analysis: dict[str, Any] | None
) -> list[dict[str, Any]]:
    payload = json.dumps(
        {
            "api_key": os.environ["TAVILY_API_KEY"],
            "query": query,
            "search_depth": "basic",
            "max_results": 5,
        }
    ).encode()
    request = urllib.request.Request(
        "https://api.tavily.com/search", data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception:
        return []
    return [
        make_match(
            item.get("title", ""),
            item.get("url", ""),
            "Tavily",
            score_search_match(
                item.get("title", ""),
                item.get("url", ""),
                query,
                result,
                garment_analysis,
                float(item.get("score", 0.0)),
            ),
        )
        for item in data.get("results", [])[:5]
    ]


def serpapi_search(
    query: str, result: dict[str, Any], garment_analysis: dict[str, Any] | None
) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {"engine": "google", "q": query, "api_key": os.environ["SERPAPI_API_KEY"]}
    )
    try:
        with urllib.request.urlopen(
            f"https://serpapi.com/search.json?{params}", timeout=12
        ) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception:
        return []
    return [
        make_match(
            item.get("title", ""),
            item.get("link", ""),
            "SerpAPI",
            score_search_match(
                item.get("title", ""), item.get("link", ""), query, result, garment_analysis
            ),
        )
        for item in data.get("organic_results", [])[:5]
    ]


def brave_search(
    query: str, result: dict[str, Any], garment_analysis: dict[str, Any] | None
) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({"q": query, "count": 5})
    request = urllib.request.Request(
        f"https://api.search.brave.com/res/v1/web/search?{params}",
        headers={
            "X-Subscription-Token": os.environ["BRAVE_SEARCH_API_KEY"],
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception:
        return []
    return [
        make_match(
            item.get("title", ""),
            item.get("url", ""),
            "Brave Search",
            score_search_match(
                item.get("title", ""), item.get("url", ""), query, result, garment_analysis
            ),
        )
        for item in data.get("web", {}).get("results", [])[:5]
    ]


def score_search_match(
    title: str,
    url: str,
    query: str,
    result: dict[str, Any],
    garment_analysis: dict[str, Any] | None,
    provider_score: float = 0.0,
) -> float:
    haystack = normalize_text(f"{title} {url}")
    query_terms = useful_terms(query)
    visible_terms = useful_terms(" ".join(result.get("visible_text", [])))
    color_terms = useful_terms(
        " ".join(
            [
                str((garment_analysis or {}).get("primary_color", "")),
                " ".join(
                    (garment_analysis or {}).get("secondary_colors", [])
                    if isinstance((garment_analysis or {}).get("secondary_colors", []), list)
                    else []
                ),
            ]
        )
    )
    category_terms = useful_terms(str((garment_analysis or {}).get("category", "")))
    if not query_terms:
        return 0.0
    query_overlap = sum(term in haystack for term in query_terms) / len(query_terms)
    visible_overlap = sum(term in haystack for term in visible_terms) / max(len(visible_terms), 1)
    color_overlap = sum(term in haystack for term in color_terms) / max(len(color_terms), 1)
    category_overlap = sum(term in haystack for term in category_terms) / max(
        len(category_terms), 1
    )
    combined = (
        query_overlap * 0.46
        + visible_overlap * 0.28
        + color_overlap * 0.12
        + category_overlap * 0.08
        + max(0.0, min(provider_score, 1.0)) * 0.06
    )
    return round(max(0.0, min(1.0, combined)), 2)


def apply_search_confidence(
    result: dict[str, Any], matches: list[dict[str, Any]]
) -> dict[str, Any]:
    if not matches:
        result["notes"] = (result.get("notes") or "") + " No online search matches were available."
        return result

    best = matches[0]
    product = result.get("product_name", {})
    if product.get("value") in {"", UNKNOWN} and best["confidence"] >= DETECTED_BRAND_THRESHOLD:
        result["product_name"] = {
            "value": best["title"],
            "confidence": best["confidence"],
            "evidence": "Online result matched OCR text and item details.",
        }
    return result


def match_known_brands(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    matches = []
    for candidate in candidates:
        text = candidate["normalized"]
        for alias, brand in BRAND_ALIASES.items():
            alias_norm = normalize_text(alias)
            if not brand_alias_matches(alias_norm, text):
                continue
            confidence = brand_confidence_from_ocr(alias_norm, text, candidate["ocr_confidence"])
            matches.append(
                {
                    "brand": brand,
                    "alias": alias,
                    "text": candidate["text"],
                    "confidence": confidence,
                    "evidence": f"OCR read '{candidate['text']}' using {', '.join(candidate['sources'])}.",
                }
            )
    matches = sorted(
        matches, key=lambda item: (item["confidence"], len(item["text"])), reverse=True
    )
    deduped = []
    seen = set()
    for match in matches:
        if match["brand"] in seen:
            continue
        seen.add(match["brand"])
        deduped.append(match)
    return deduped


def brand_alias_matches(alias: str, text: str) -> bool:
    if alias == text:
        return True
    if len(alias) <= 3:
        return re.search(rf"\b{re.escape(alias)}\b", text) is not None
    return alias in text


def brand_confidence_from_ocr(alias: str, text: str, ocr_confidence: float) -> float:
    exactness = 1.0 if alias == text else min(len(alias) / max(len(text), 1), 1.0)
    length_evidence = min(len(alias) / 18, 1.0)
    confidence = ocr_confidence * 0.72 + exactness * 0.2 + length_evidence * 0.08
    return round(max(0.0, min(0.99, confidence)), 2)


def normalize_vision_brand_result(result: dict[str, Any]) -> dict[str, Any]:
    visible_text = result.get("visible_text", [])
    possible_brand = result.get("possible_brand", {})
    product_name = result.get("product_name", {})
    brand = normalize_value(possible_brand)
    product = normalize_value(product_name)
    if brand["value"] != UNKNOWN and not has_visible_evidence(
        {"evidence": brand.get("evidence", ""), "value": brand["value"]}
    ):
        brand["confidence"] = min(brand["confidence"], 0.49)
    return {
        "brand": brand,
        "product_name": product,
        "visible_text": visible_text if isinstance(visible_text, list) else [],
        "search_matches": [],
        "notes": str(brand.get("evidence", "")),
        "confidence_explanation": "OpenAI Vision confidence is used only when its evidence mentions visible logo, text, tag, label, or graphic details.",
    }


def has_visible_evidence(value: dict[str, Any]) -> bool:
    evidence = normalize_text(str(value.get("evidence", "")))
    if re.search(r"\b(no|not|without|unclear|unreadable|cannot)\b", evidence):
        return False
    return any(
        term in evidence
        for term in ["logo", "text", "tag", "label", "graphic", "visible", "read", "transcribe"]
    )


def make_match(title: str, url: str, source: str, confidence: float) -> dict[str, Any]:
    return {
        "title": title or "Untitled result",
        "url": url or "",
        "source": source,
        "confidence": round(max(0.0, min(1.0, confidence)), 2),
    }


def normalize_brand_result(result: dict[str, Any]) -> dict[str, Any]:
    brand = normalize_value(result.get("brand", {}))
    product = normalize_value(result.get("product_name", {}))
    matches = result.get("search_matches", [])
    if not isinstance(matches, list):
        matches = []
    return {
        "brand": brand,
        "product_name": product,
        "search_matches": [
            make_match(
                match.get("title", ""),
                match.get("url", ""),
                match.get("source", ""),
                float(match.get("confidence", 0.0)),
            )
            for match in matches[:5]
            if isinstance(match, dict)
        ],
        "visible_text": result.get("visible_text", [])
        if isinstance(result.get("visible_text", []), list)
        else [],
        "ocr_debug": result.get("ocr_debug", {})
        if isinstance(result.get("ocr_debug", {}), dict)
        else {},
        "possible_brand_matches": result.get("possible_brand_matches", [])
        if isinstance(result.get("possible_brand_matches", []), list)
        else [],
        "search_query": str(result.get("search_query", "")),
        "notes": str(result.get("notes", "")),
        "confidence_explanation": str(result.get("confidence_explanation", "")),
    }


def normalize_value(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"value": UNKNOWN, "confidence": 0.0, "evidence": ""}
    raw = str(value.get("value", "")).strip() or UNKNOWN
    if raw.lower() == "unknown":
        raw = UNKNOWN
    confidence = value.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence <= 0 and raw != UNKNOWN:
        raw = UNKNOWN
    return {
        "value": raw,
        "confidence": round(max(0.0, min(1.0, confidence)), 2),
        "evidence": str(value.get("evidence", "")),
    }


def explain_brand_confidence(
    matches: list[dict[str, Any]], candidates: list[dict[str, Any]], error: str
) -> str:
    if error:
        return error
    if matches:
        best = matches[0]
        return (
            f"Brand confidence for {best['brand']} is based on OCR text '{best['text']}', "
            f"OCR confidence, text exactness, and brand-name length."
        )
    if candidates:
        return (
            "OCR found text, but none of it matched the known brand list, so brand remains Unknown."
        )
    return "No OCR text was found, so brand confidence is 0."


def clean_candidate(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9&.' -]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -_.")
    return cleaned


def normalize_text(text: str) -> str:
    cleaned = clean_candidate(text).lower()
    cleaned = cleaned.replace("&", " and ")
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def is_useful_text(text: str) -> bool:
    normalized = normalize_text(text)
    if len(normalized) < 2:
        return False
    if normalized in JUNK_WORDS:
        return False
    if normalized.isdigit():
        return False
    letters = sum(ch.isalpha() for ch in normalized)
    return letters >= max(2, len(normalized.replace(" ", "")) // 2)


def useful_terms(text: str) -> list[str]:
    return [
        term for term in normalize_text(text).split() if term not in JUNK_WORDS and len(term) > 1
    ]


def merge_unique(first: list[Any], second: list[Any]) -> list[str]:
    values = []
    seen = set()
    for item in [*first, *second]:
        text = str(item).strip()
        key = normalize_text(text)
        if not key or key in seen:
            continue
        seen.add(key)
        values.append(text)
    return values


def mean_score(scores: list[float]) -> float:
    return sum(scores) / len(scores) if scores else 0.0
