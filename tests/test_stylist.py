import itertools
import os
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

import brand_search
import stylist
import vision
import wardrobe
from storage import read_records, write_records


class StylistTests(unittest.TestCase):
    def test_prompt_boundaries(self):
        for prompt, expected in [
            ("business casual interview", "Business Casual"),
            ("Sunday brunch", "Smart Casual"),
            ("informal", "Casual"),
            ("running", "Gym"),
            ("smart casual", "Smart Casual"),
        ]:
            self.assertEqual(stylist.interpret_prompt(prompt)["formality"], expected)

    def test_heap_agrees_with_full_sort(self):
        groups = [
            [
                dict(
                    id=f"{category}{i}",
                    category=category,
                    primary_color=color,
                    season="Summer",
                    formality="Gym",
                )
                for i, color in enumerate(["Black", "Blue", "Orange"])
            ]
            for category in ["Top", "Bottom", "Shoes"]
        ]
        items = sum(groups, [])
        prompt = "winter wedding"
        profile = stylist.interpret_prompt(prompt)
        combos = list(itertools.product(*groups))
        combos.sort(key=lambda c: stylist.score_outfit(list(c), profile)[0], reverse=True)
        looks = stylist.generate_outfits(items + items, prompt, max_results=4)
        self.assertEqual([look["items"] for look in looks], [list(c) for c in combos[:4]])
        self.assertIn("season fit is 0/100", looks[0]["explanation"])
        self.assertEqual(stylist.generate_outfits(items[:6]), [])

    def test_storage_rejects_damaged_data(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.json"
            write_records(path, [{"id": "a"}])
            self.assertEqual(read_records(path), [{"id": "a"}])
            for raw in ["[", "{}", "[null]"]:
                path.write_text(raw)
                with self.assertRaises(ValueError):
                    read_records(path)
                self.assertEqual(path.read_text(), raw)

    def test_image_path_cannot_escape(self):
        with self.assertRaises(ValueError):
            wardrobe.resolve_image_path({"image_path": "wardrobe_images/../app.py"})

    def test_negative_brand_evidence(self):
        self.assertFalse(brand_search.has_visible_evidence({"evidence": "No visible logo or text"}))

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"})
    @patch("vision.analyze_with_openai")
    def test_local_image_analysis_by_default(self, cloud):
        buf = BytesIO()
        Image.new("RGB", (100, 100), "red").save(buf, format="PNG")
        result = vision.analyze_clothing_image(buf.getvalue())
        cloud.assert_not_called()
        self.assertEqual(result["primary_color"], "Red")
