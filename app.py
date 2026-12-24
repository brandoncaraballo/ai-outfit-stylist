from __future__ import annotations

import hashlib
from html import escape
from pathlib import Path

import streamlit as st

from brand_search import DETECTED_BRAND_THRESHOLD, analyze_brand_product
from inspiration import get_style_inspiration
from saved_outfits import (
    delete_saved_outfit,
    load_saved_outfits,
    save_outfit,
    toggle_favorite,
)
from stylist import (
    AESTHETICS,
    CATEGORIES,
    COLORS,
    FORMALITIES,
    MATERIALS,
    PATTERNS,
    SEASONS,
    generate_outfits,
    generate_style_insights,
    missing_required_categories,
    wardrobe_counts,
)
from vision import COLOR_PALETTE, analyze_clothing_image
from wardrobe import (
    delete_item,
    ensure_storage,
    load_wardrobe,
    resolve_image_path,
    save_uploaded_item,
)


st.set_page_config(page_title="ClosetAI", page_icon="CA", layout="wide")


def load_css() -> None:
    """Load the premium responsive stylesheet."""
    css_path = Path(__file__).resolve().parent / "styles.css"
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True
        )


def label(value: str) -> str:
    return str(value).replace("-", " ").replace("_", " ").title()


def option_index(options: list[str], value: str) -> int:
    normalized = str(value).strip().lower().replace(" ", "-")
    normalized_options = [option.lower().replace(" ", "-") for option in options]
    return normalized_options.index(normalized) if normalized in normalized_options else 0


def file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def item_title(item: dict) -> str:
    color = label(item.get("primary_color", item.get("color", "Neutral")))
    category = label(item.get("category", "Item"))
    return f"{color} {category}"


def match_status(value: str, confidence: float) -> str:
    if not value or value == "Unknown":
        return "Unknown"
    return "Detected" if confidence >= DETECTED_BRAND_THRESHOLD else "Possible match"


def format_percent(value: float) -> str:
    return f"{int(round(max(0.0, min(1.0, float(value))) * 100))}%"


def rgb_css(rgb: list[int] | tuple[int, int, int]) -> str:
    if not isinstance(rgb, (list, tuple)) or len(rgb) != 3:
        rgb = [0, 0, 0]
    channels = [int(max(0, min(255, float(channel)))) for channel in rgb]
    return f"rgb({channels[0]}, {channels[1]}, {channels[2]})"


def color_rows_from_analysis(analysis: dict) -> list[dict]:
    colors = analysis.get("all_detected_colors", [])
    if not colors and analysis.get("primary_color"):
        colors = [
            {
                "value": analysis.get("primary_color", "Black"),
                "rgb": list(COLOR_PALETTE.get(analysis.get("primary_color", "Black"), (0, 0, 0))),
                "percentage": analysis.get("confidence", 0.0),
                "confidence": analysis.get("confidence", 0.0),
            }
        ]
    rows = []
    for color in colors:
        rgb = color.get("rgb", COLOR_PALETTE.get(color.get("value", "Black"), (0, 0, 0)))
        rows.append(
            {
                "Use": True,
                "Color": color.get("value", "Black"),
                "Percentage": round(float(color.get("percentage", 0.0)), 4),
                "Confidence": round(
                    float(color.get("confidence", color.get("percentage", 0.0))), 4
                ),
                "R": int(rgb[0]),
                "G": int(rgb[1]),
                "B": int(rgb[2]),
            }
        )
    return rows


def color_records_from_rows(rows: list[dict]) -> list[dict]:
    records = []
    for row in rows:
        if not row.get("Use", True):
            continue
        name = row.get("Color") or "Black"
        rgb = [
            int(max(0, min(255, float(row.get("R", 0) or 0)))),
            int(max(0, min(255, float(row.get("G", 0) or 0)))),
            int(max(0, min(255, float(row.get("B", 0) or 0)))),
        ]
        percentage = max(0.0, min(1.0, float(row.get("Percentage", 0.0) or 0.0)))
        confidence = max(0.0, min(1.0, float(row.get("Confidence", percentage) or percentage)))
        records.append(
            {
                "value": name,
                "rgb": rgb,
                "percentage": round(percentage, 4),
                "confidence": round(confidence, 4),
            }
        )
    return sorted(records, key=lambda color: color["percentage"], reverse=True)


def as_records(table_value) -> list[dict]:
    if hasattr(table_value, "to_dict"):
        return table_value.to_dict("records")
    return table_value if isinstance(table_value, list) else []


def render_color_swatches(colors: list[dict]) -> None:
    if not colors:
        return
    cards = []
    for color in colors:
        name = escape(str(color.get("value", "Unknown")))
        rgb = color.get("rgb", [0, 0, 0])
        cards.append(
            f"""
            <div class="color-swatch-card">
                <div class="color-swatch" style="background:{rgb_css(rgb)}"></div>
                <div>
                    <strong>{name}</strong>
                    <span>{format_percent(color.get("percentage", 0.0))} of garment</span>
                    <span>RGB {escape(str(rgb))} | Confidence {format_percent(color.get("confidence", 0.0))}</span>
                </div>
            </div>
            """
        )
    st.markdown(f"<div class='color-swatch-grid'>{''.join(cards)}</div>", unsafe_allow_html=True)


def render_section_header(title: str, subtitle: str = "") -> None:
    subtitle_html = f"<p>{escape(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f"""
        <div class="section-heading">
            <h2>{escape(title)}</h2>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(message: str, detail: str = "") -> None:
    detail_html = f"<p>{escape(detail)}</p>" if detail else ""
    st.markdown(
        f"""
        <div class="empty-state">
            <strong>{escape(message)}</strong>
            {detail_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ocr_debug(image_bytes: bytes, brand_analysis: dict, analysis: dict) -> None:
    debug = brand_analysis.get("ocr_debug", {})
    with st.expander("OCR/debug results", expanded=True):
        st.image(image_bytes, caption="Original uploaded image", width="stretch")
        st.markdown("**OCR extracted text**")
        raw_text = debug.get("raw_text", [])
        st.code("\n\n".join(raw_text) if raw_text else "No raw OCR text found.")
        st.markdown("**Cleaned text candidates**")
        cleaned = debug.get("cleaned_text_candidates", [])
        st.write(cleaned or "No cleaned text candidates.")
        st.markdown("**Possible brand matches**")
        matches = brand_analysis.get("possible_brand_matches", [])
        st.json(matches or [])
        st.markdown("**Confidence calculation**")
        evidence = [
            brand_analysis.get("confidence_explanation", ""),
            *(analysis.get("confidence_evidence", []) or []),
        ]
        st.write(
            "\n".join(part for part in evidence if part) or "No confidence evidence available."
        )


def render_metric_card(label_text: str, value: int | str) -> None:
    st.markdown(
        f"""
        <div class="closet-metric">
            <span>{label_text}</span>
            <strong>{value}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_item_image(item: dict, caption: str | None = None) -> None:
    image_path = resolve_image_path(item)
    if image_path.exists():
        st.image(str(image_path), caption=caption, width="stretch")
    else:
        st.warning("Image file missing.")


def render_item_card(item: dict, show_delete: bool = True, key_prefix: str = "item") -> None:
    with st.container(border=True):
        render_item_image(item)
        st.markdown(
            f"<div class='product-title'>{escape(item_title(item))}</div>", unsafe_allow_html=True
        )
        st.caption(
            f"{label(item.get('style', 'Minimalist'))} | "
            f"{label(item.get('season', 'All Season'))} | "
            f"{label(item.get('formality', 'Smart Casual'))}"
        )
        chip_values = [
            item.get("category", "Item"),
            item.get("primary_color", "Neutral"),
            item.get("season", "All Season"),
            item.get("style", "Minimalist"),
            item.get("brand", "Unknown") if item.get("brand") not in {"", "Unknown"} else "",
            item.get("product_name", "Unknown")
            if item.get("product_name") not in {"", "Unknown"}
            else "",
            item.get("pattern", "solid"),
            item.get("material", "unknown"),
            f"{int(float(item.get('confidence', 0.0)) * 100)}% confidence",
        ]
        st.markdown(
            '<div class="chip-row">'
            + "".join(f"<span>{escape(str(label(value)))}</span>" for value in chip_values if value)
            + "</div>",
            unsafe_allow_html=True,
        )
        if item.get("notes"):
            st.write(item["notes"])
        if show_delete and st.button("Delete item", key=f"{key_prefix}_delete_{item['id']}"):
            delete_item(item["id"])
            st.session_state["notice"] = "Wardrobe item deleted."
            st.rerun()


def render_outfit_card(outfit: dict, prompt: str, index: int, allow_save: bool = True) -> None:
    with st.container(border=True):
        st.markdown("<div class='moodboard-card'>", unsafe_allow_html=True)
        top_col, action_col = st.columns([4, 1])
        with top_col:
            st.markdown(
                f"<div class='look-title'>Look {index}: {escape(outfit.get('title', 'Curated Outfit'))}</div>",
                unsafe_allow_html=True,
            )
            st.caption(f"ClosetAI score: {outfit['score']} / 100")
        with action_col:
            st.metric("Score", outfit["score"])

        image_cols = st.columns(len(outfit["items"]))
        for col, item in zip(image_cols, outfit["items"]):
            with col:
                render_item_image(item, label(item.get("category", "Item")))
                st.caption(
                    f"{label(item.get('primary_color', 'neutral'))} | {label(item.get('style', 'minimalist'))}"
                )

        st.write(outfit["explanation"])
        score_parts = outfit.get("scores", {})
        st.markdown(
            '<div class="chip-row">'
            + "".join(f"<span>{label(name)} {value}</span>" for name, value in score_parts.items())
            + "</div>",
            unsafe_allow_html=True,
        )

        if allow_save and st.button(
            "Save outfit", key=f"save_outfit_{index}_{outfit['fingerprint']}"
        ):
            save_outfit(outfit, prompt)
            st.session_state["notice"] = "Outfit saved."
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


load_css()
ensure_storage()

try:
    items = load_wardrobe()
    saved_outfits = load_saved_outfits()
except ValueError as error:
    st.error(str(error))
    st.stop()
counts = wardrobe_counts(items)

if "notice" in st.session_state:
    st.success(st.session_state.pop("notice"))

st.markdown(
    """
    <section class="closet-hero">
        <div>
            <p class="eyebrow">ClosetAI</p>
            <h1>What can I wear today?</h1>
            <p>Add a top, bottoms and shoes. Try an occasion and compare how each outfit scores.</p>
        </div>
        <div class="hero-bubbles" aria-hidden="true">
            <span></span>
            <span></span>
            <span></span>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### ClosetAI")
    allow_cloud = st.checkbox(
        "Allow OpenAI analysis",
        value=False,
        disabled=not get_style_inspiration.api_key_available(),
        help="Sends uploaded images, outfit prompts and wardrobe descriptions to OpenAI.",
    )
    st.caption(
        "Online brand search is a separate action and can send recognized text to a search provider."
    )
    show_debug = st.checkbox("Show OCR/debug results", value=False)
    st.divider()
    render_metric_card("Wardrobe", len(items))
    render_metric_card("Saved looks", len(saved_outfits))

dashboard_tab, add_tab, wardrobe_tab, outfit_tab, saved_tab, insights_tab = st.tabs(
    ["Dashboard", "Add Item", "Wardrobe", "Outfits", "Saved", "Insights"]
)

with dashboard_tab:
    render_section_header(
        "Wardrobe Overview", "A quick pulse check on the pieces ClosetAI can style today."
    )
    metric_cols = st.columns(5)
    metrics = [
        ("Total", len(items)),
        ("Tops", counts.get("Top", 0)),
        ("Bottoms", counts.get("Bottom", 0)),
        ("Shoes", counts.get("Shoes", 0)),
        ("Accessories", counts.get("Accessory", 0)),
    ]
    for col, (name, value) in zip(metric_cols, metrics):
        with col:
            render_metric_card(name, value)

    render_section_header("Recently Added")
    recent_items = sorted(items, key=lambda item: item.get("created_at", ""), reverse=True)[:4]
    if not recent_items:
        render_empty_state(
            "Your closet is waiting for its first piece.",
            "Add a photo in the Add Item tab and ClosetAI will start building your wardrobe.",
        )
    else:
        for col, item in zip(st.columns(len(recent_items)), recent_items):
            with col:
                render_item_card(item, show_delete=False, key_prefix="recent")

    render_section_header("Outfit Generator")
    if missing_required_categories(items):
        st.markdown(
            "<div class='insight-card'>Add one top, bottom, and pair of shoes to unlock generated looks.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='insight-card'>Your wardrobe is ready. Open the Outfits tab and tell ClosetAI what you are dressing for today.</div>",
            unsafe_allow_html=True,
        )

    render_section_header("Saved Outfits")
    if not saved_outfits:
        render_empty_state(
            "No saved outfits yet.",
            "Generate a look, save your favorites, and build your own mini moodboard.",
        )
    else:
        for saved in saved_outfits[:2]:
            st.markdown(
                f"<div class='insight-card'><strong>{escape(str(saved.get('title', 'Saved Look')))}</strong><br>"
                f"Score {saved.get('score', 0)} | {escape(str(saved.get('prompt', 'No prompt')))}</div>",
                unsafe_allow_html=True,
            )

    render_section_header("Style Insights")
    for insight in generate_style_insights(items)[:3]:
        st.markdown(
            f"<div class='insight-card'>{escape(str(insight))}</div>", unsafe_allow_html=True
        )

with add_tab:
    render_section_header(
        "Add Item", "Drop in a piece, review the details, and save it once everything feels right."
    )

    with st.container(border=True):
        st.markdown(
            """
            <div class="upload-intro">
                <strong>Add a wardrobe photo</strong>
                <span>Use a clear photo with the full item visible. ClosetAI will read colors, details, and any visible brand text.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload from Photo Library, Take Photo, or Browse",
            accept_multiple_files=False,
            help="Works with common iPhone photo uploads such as JPEG and PNG. HEIC support depends on your local Pillow install.",
        )

    if uploaded_file:
        image_bytes = uploaded_file.getvalue()
        current_hash = (file_hash(image_bytes), allow_cloud)
        if st.session_state.get("pending_hash") != current_hash:
            with st.spinner("Analyzing garment..."):
                analysis = analyze_clothing_image(
                    image_bytes,
                    filename=uploaded_file.name,
                    allow_cloud=allow_cloud,
                )
                st.session_state["pending_analysis"] = analysis
                st.session_state["pending_brand_analysis"] = analyze_brand_product(
                    image_bytes,
                    filename=uploaded_file.name,
                    allow_cloud=allow_cloud,
                    garment_analysis=analysis,
                    include_search=False,
                )
            st.session_state["pending_hash"] = current_hash
            st.session_state["pending_image_bytes"] = image_bytes
            st.session_state["pending_filename"] = uploaded_file.name

        analysis = st.session_state["pending_analysis"]
        brand_analysis = st.session_state.get("pending_brand_analysis") or analyze_brand_product(
            image_bytes,
            filename=uploaded_file.name,
            allow_cloud=allow_cloud,
            garment_analysis=analysis,
            include_search=False,
        )
        st.session_state["pending_brand_analysis"] = brand_analysis
        preview_col, edit_col = st.columns([1, 1])
        with preview_col:
            st.image(image_bytes, caption="Uploaded item", width="stretch")
            confidence_percent = format_percent(analysis.get("confidence", 0.0))
            primary_color_detail = analysis.get("color_analysis", {}).get("primary_color", {})
            primary_color_confidence = format_percent(
                primary_color_detail.get("confidence", analysis.get("confidence", 0.0))
            )
            st.markdown(
                f"<div class='analysis-badge'>Evidence confidence: {confidence_percent}<br>"
                f"Primary color confidence: {primary_color_confidence}</div>",
                unsafe_allow_html=True,
            )
            render_color_swatches(analysis.get("all_detected_colors", []))
            brand_value = brand_analysis.get("brand", {}).get("value", "Unknown")
            brand_confidence = float(brand_analysis.get("brand", {}).get("confidence", 0.0))
            product_value = brand_analysis.get("product_name", {}).get("value", "Unknown")
            product_confidence = float(
                brand_analysis.get("product_name", {}).get("confidence", 0.0)
            )
            st.markdown(
                f"<div class='analysis-badge'>{match_status(brand_value, brand_confidence)} brand: "
                f"{escape(brand_value)} ({format_percent(brand_confidence)})<br>"
                f"{match_status(product_value, product_confidence)} product: "
                f"{escape(product_value)} ({format_percent(product_confidence)})</div>",
                unsafe_allow_html=True,
            )
            if brand_value == "Unknown" and brand_analysis.get("visible_text"):
                st.info(
                    "OCR found text but no known brand match. Is this the brand or graphic text?"
                )
            if show_debug:
                render_ocr_debug(image_bytes, brand_analysis, analysis)

        with edit_col:
            if st.button("Search brand/product online", key="brand_product_search"):
                with st.spinner("Checking brand/product evidence..."):
                    st.session_state["pending_brand_analysis"] = analyze_brand_product(
                        st.session_state["pending_image_bytes"],
                        filename=st.session_state["pending_filename"],
                        allow_cloud=allow_cloud,
                        garment_analysis=analysis,
                        include_search=True,
                    )
                st.rerun()

            brand_analysis = st.session_state["pending_brand_analysis"]
            brand_value = brand_analysis.get("brand", {}).get("value", "Unknown")
            brand_confidence = float(brand_analysis.get("brand", {}).get("confidence", 0.0))
            product_value = brand_analysis.get("product_name", {}).get("value", "Unknown")
            product_confidence = float(
                brand_analysis.get("product_name", {}).get("confidence", 0.0)
            )
            search_matches = brand_analysis.get("search_matches", [])
            selected_match = None
            if search_matches:
                match_options = ["Manual / no match"] + [
                    f"{match['title']} ({match['source']}, {format_percent(match['confidence'])})"
                    for match in search_matches
                ]
                selected_label = st.selectbox("Possible matches", match_options)
                if selected_label != "Manual / no match":
                    selected_match = search_matches[match_options.index(selected_label) - 1]
                    product_value = selected_match["title"]
                    product_confidence = selected_match["confidence"]
            if brand_analysis.get("notes"):
                st.caption(brand_analysis["notes"])

            with st.form("confirm_item_form"):
                brand_needs_confirmation = (
                    brand_value != "Unknown" and brand_confidence < DETECTED_BRAND_THRESHOLD
                )
                product_needs_confirmation = (
                    product_value != "Unknown" and product_confidence < DETECTED_BRAND_THRESHOLD
                )
                if brand_needs_confirmation:
                    st.warning(
                        "Possible brand only. Confirm it before ClosetAI saves it as the brand."
                    )
                if product_needs_confirmation:
                    st.warning(
                        "Possible product only. Confirm it before ClosetAI saves it as the product name."
                    )
                confirm_possible_brand = (
                    st.checkbox("Confirm possible brand", value=False)
                    if brand_needs_confirmation
                    else True
                )
                confirm_possible_product = (
                    st.checkbox("Confirm possible product name", value=False)
                    if product_needs_confirmation
                    else True
                )
                visible_text = brand_analysis.get("visible_text", [])
                brand_placeholder = "Try a brand name, or use OCR text if it is a label"
                if brand_value == "Unknown" and visible_text:
                    brand_placeholder = f"OCR text: {', '.join(visible_text[:3])}"
                brand = st.text_input(
                    "Brand",
                    value="" if brand_value == "Unknown" else brand_value,
                    placeholder=brand_placeholder,
                )
                product_name = st.text_input(
                    "Product name", value="" if product_value == "Unknown" else product_value
                )
                category = st.selectbox(
                    "Category",
                    CATEGORIES,
                    index=option_index(CATEGORIES, analysis.get("category", "Top")),
                )

                st.markdown("#### Detected Colors")
                st.caption(
                    "Edit, add, or remove colors before saving. Confidence is the pixel share or edited evidence you keep."
                )
                color_editor_value = st.data_editor(
                    color_rows_from_analysis(analysis),
                    hide_index=True,
                    num_rows="dynamic",
                    use_container_width=True,
                    column_config={
                        "Use": st.column_config.CheckboxColumn("Use"),
                        "Color": st.column_config.SelectboxColumn("Color", options=COLORS),
                        "Percentage": st.column_config.NumberColumn(
                            "Percentage", min_value=0.0, max_value=1.0, step=0.01
                        ),
                        "Confidence": st.column_config.NumberColumn(
                            "Confidence", min_value=0.0, max_value=1.0, step=0.01
                        ),
                        "R": st.column_config.NumberColumn("R", min_value=0, max_value=255, step=1),
                        "G": st.column_config.NumberColumn("G", min_value=0, max_value=255, step=1),
                        "B": st.column_config.NumberColumn("B", min_value=0, max_value=255, step=1),
                    },
                    key=f"color_editor_{st.session_state['pending_hash']}",
                )
                edited_color_records = color_records_from_rows(as_records(color_editor_value))
                default_primary = (
                    edited_color_records[0]["value"]
                    if edited_color_records
                    else analysis.get("primary_color", "Black")
                )
                primary_color = st.selectbox(
                    "Primary Color",
                    COLORS,
                    index=option_index(COLORS, default_primary),
                )
                default_secondary_colors = [
                    color["value"]
                    for color in edited_color_records
                    if color["value"] != primary_color
                ] or [color for color in analysis.get("secondary_colors", []) if color in COLORS]
                secondary_colors = st.multiselect(
                    "Secondary Colors",
                    COLORS,
                    default=[color for color in default_secondary_colors if color in COLORS],
                )
                season = st.selectbox(
                    "Season",
                    SEASONS,
                    index=option_index(SEASONS, analysis.get("season", "All Season")),
                )
                formality = st.selectbox(
                    "Formality Level",
                    FORMALITIES,
                    index=option_index(FORMALITIES, analysis.get("formality", "Smart Casual")),
                )
                style = st.selectbox(
                    "Style Aesthetic",
                    AESTHETICS,
                    index=option_index(AESTHETICS, analysis.get("style", "Minimalist")),
                )
                material = st.selectbox(
                    "Material",
                    MATERIALS,
                    index=option_index(MATERIALS, analysis.get("material", "Unknown")),
                )
                pattern = st.selectbox(
                    "Pattern",
                    PATTERNS,
                    index=option_index(PATTERNS, analysis.get("pattern", "Solid")),
                )
                notes = st.text_area(
                    "Notes",
                    placeholder="Fit, brand, sentimental detail, styling idea...",
                    height=110,
                )
                confirmed = st.form_submit_button("Confirm Item", type="primary")

            if confirmed:
                brand_text = brand.strip()
                product_text = product_name.strip()
                if (
                    brand_text == brand_value
                    and brand_text
                    and (brand_confidence >= DETECTED_BRAND_THRESHOLD or confirm_possible_brand)
                ):
                    saved_brand = brand_text
                    saved_brand_confidence = brand_confidence
                elif brand_text and brand_text != brand_value:
                    saved_brand = brand_text
                    saved_brand_confidence = 0.0
                else:
                    saved_brand = "Unknown"
                    saved_brand_confidence = 0.0

                if (
                    product_text == product_value
                    and product_text
                    and (product_confidence >= DETECTED_BRAND_THRESHOLD or confirm_possible_product)
                ):
                    saved_product = product_text
                    saved_product_confidence = product_confidence
                elif product_text and product_text != product_value:
                    saved_product = product_text
                    saved_product_confidence = 0.0
                else:
                    saved_product = "Unknown"
                    saved_product_confidence = 0.0

                saved_color_records = color_records_from_rows(as_records(color_editor_value))
                attributes = {
                    "category": category,
                    "primary_color": primary_color,
                    "secondary_colors": secondary_colors,
                    "all_detected_colors": saved_color_records,
                    "color_analysis": {
                        "primary_color": next(
                            (
                                color
                                for color in saved_color_records
                                if color["value"] == primary_color
                            ),
                            {},
                        ),
                        "secondary_colors": [
                            color
                            for color in saved_color_records
                            if color["value"] in secondary_colors
                        ],
                        "all_detected_colors": saved_color_records,
                    },
                    "season": season,
                    "formality": formality,
                    "style": style,
                    "material": material,
                    "pattern": pattern,
                    "brand": saved_brand,
                    "brand_confidence": saved_brand_confidence,
                    "product_name": saved_product,
                    "product_confidence": saved_product_confidence,
                    "brand_search_matches": search_matches,
                    "brand_visible_text": brand_analysis.get("visible_text", []),
                    "possible_brand_matches": brand_analysis.get("possible_brand_matches", []),
                    "brand_notes": brand_analysis.get("notes", ""),
                    "confidence": analysis.get("confidence", 0.0),
                    "attribute_confidences": analysis.get("attribute_confidences", {}),
                    "confidence_evidence": analysis.get("confidence_evidence", []),
                    "analysis_source": analysis.get("source", "local"),
                }
                save_uploaded_item(
                    image_bytes=st.session_state["pending_image_bytes"],
                    original_filename=st.session_state["pending_filename"],
                    attributes=attributes,
                    notes=notes,
                )
                for key in [
                    "pending_analysis",
                    "pending_brand_analysis",
                    "pending_hash",
                    "pending_image_bytes",
                    "pending_filename",
                ]:
                    st.session_state.pop(key, None)
                st.session_state["notice"] = "Item confirmed and added to ClosetAI."
                st.rerun()

with wardrobe_tab:
    render_section_header("Wardrobe", "Browse your pieces like a soft little shopping edit.")
    if not items:
        render_empty_state(
            "Your closet is waiting for its first piece.",
            "Upload your first item and it will appear here as a product-style card.",
        )
    else:
        filter_cols = st.columns(4)
        with filter_cols[0]:
            selected_categories = st.multiselect("Category", CATEGORIES, default=CATEGORIES)
        with filter_cols[1]:
            selected_styles = st.multiselect("Style", AESTHETICS, default=AESTHETICS)
        with filter_cols[2]:
            selected_seasons = st.multiselect("Season", SEASONS, default=SEASONS)
        with filter_cols[3]:
            selected_formalities = st.multiselect("Formality", FORMALITIES, default=FORMALITIES)

        visible_items = [
            item
            for item in items
            if item.get("category") in selected_categories
            and item.get("style") in selected_styles
            and item.get("season") in selected_seasons
            and item.get("formality") in selected_formalities
        ]

        if not visible_items:
            render_empty_state(
                "No pieces match those filters.",
                "Try loosening category, season, style, or formality.",
            )
        else:
            columns = st.columns(3)
            for index, item in enumerate(visible_items):
                with columns[index % 3]:
                    render_item_card(item, key_prefix="wardrobe")

with outfit_tab:
    render_section_header(
        "Outfit Generator", "Tell ClosetAI the vibe and get styled looks that feel intentional."
    )
    prompt = st.text_area(
        "What are you dressing for today?",
        placeholder=(
            "Dinner date, Rutgers game day, internship interview, summer vacation, "
            "NYC streetwear, FC Barcelona match, night out with friends..."
        ),
        height=130,
        key="outfit_prompt",
    )
    st.caption(
        "Examples: Dinner date | Rutgers game day | Internship interview | Summer vacation | NYC streetwear"
    )

    missing = missing_required_categories(items)
    generate_clicked = st.button("Generate styled outfits", type="primary")
    if missing:
        st.warning(
            "Add at least one "
            + ", one ".join(label(category) for category in missing)
            + " before generating outfits."
        )
    elif generate_clicked:
        with st.spinner("Curating looks..."):
            inspiration = get_style_inspiration(prompt, items, allow_cloud=allow_cloud)
            outfits = generate_outfits(items, prompt=prompt, inspiration=inspiration, max_results=8)
        st.session_state["generated_outfits"] = outfits
        st.session_state["latest_inspiration"] = inspiration

    inspiration = st.session_state.get("latest_inspiration")
    if inspiration:
        st.markdown("#### Inspiration")
        st.markdown(
            f"<div class='insight-card'>{escape(str(inspiration['summary']))}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="chip-row">'
            + "".join(
                f"<span>{escape(str(suggestion))}</span>"
                for suggestion in inspiration.get("suggestions", [])[:4]
            )
            + "</div>",
            unsafe_allow_html=True,
        )

    generated_outfits = st.session_state.get("generated_outfits", [])
    if generated_outfits:
        for index, outfit in enumerate(generated_outfits, start=1):
            render_outfit_card(outfit, prompt, index)

with saved_tab:
    render_section_header("Saved Outfits", "Your favorite looks, ready to revisit.")
    if not saved_outfits:
        render_empty_state(
            "Saved outfits will appear here.",
            "Once a look feels like you, save it and come back anytime.",
        )
    else:
        item_lookup = {item["id"]: item for item in items}
        for index, saved in enumerate(saved_outfits, start=1):
            resolved_items = [
                item_lookup[item_id]
                for item_id in saved.get("item_ids", [])
                if item_id in item_lookup
            ]
            with st.container(border=True):
                title = saved.get("title", f"Saved Look {index}")
                favorite = "Favorite" if saved.get("favorite") else "Not favorite"
                st.markdown(f"### {title}")
                st.caption(
                    f"{favorite} | Score {saved.get('score', 0)} | {escape(str(saved.get('prompt', 'No prompt')))}"
                )
                if resolved_items:
                    cols = st.columns(len(resolved_items))
                    for col, item in zip(cols, resolved_items):
                        with col:
                            render_item_image(item, label(item.get("category", "Item")))
                else:
                    st.warning("Some original wardrobe items were deleted.")
                st.write(saved.get("explanation", "No explanation saved."))
                button_cols = st.columns(2)
                with button_cols[0]:
                    if st.button("Toggle favorite", key=f"favorite_{saved['id']}"):
                        toggle_favorite(saved["id"])
                        st.rerun()
                with button_cols[1]:
                    if st.button("Delete saved outfit", key=f"delete_saved_{saved['id']}"):
                        delete_saved_outfit(saved["id"])
                        st.rerun()

with insights_tab:
    render_section_header(
        "Style Insights",
        "A softer read on what your wardrobe does well and what it might be missing.",
    )
    insights = generate_style_insights(items)
    for insight in insights:
        st.markdown(
            f"<div class='insight-card'>{escape(str(insight))}</div>", unsafe_allow_html=True
        )

    render_section_header("Wardrobe Balance")
    if items:
        category_cols = st.columns(len(CATEGORIES))
        for col, category in zip(category_cols, CATEGORIES):
            with col:
                render_metric_card(label(category), counts.get(category, 0))
    else:
        render_empty_state(
            "Insights get stronger as you add more items.",
            "Start with a top, bottom, and shoes for the first useful wardrobe read.",
        )

st.caption("Wardrobe and saved looks are stored on this computer.")
