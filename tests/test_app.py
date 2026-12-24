from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

import saved_outfits
import wardrobe


class AppTests(TestCase):
    def test_local_review_generate_and_save(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with (
                patch.multiple(
                    wardrobe,
                    BASE_DIR=root,
                    IMAGE_DIR=root / "wardrobe_images",
                    DATA_FILE=root / "wardrobe.json",
                ),
                patch.object(saved_outfits, "DATA_FILE", root / "saved.json"),
            ):
                for category, color in [("Top", "White"), ("Bottom", "Blue"), ("Shoes", "Black")]:
                    photo = BytesIO()
                    Image.new("RGB", (64, 64), color).save(photo, format="PNG")
                    wardrobe.save_uploaded_item(
                        photo.getvalue(), "test.png", {"category": category, "primary_color": color}
                    )

                app = AppTest.from_file(
                    str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15
                ).run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.tabs), 6)
                app.text_area(key="outfit_prompt").set_value("Internship interview")
                for action in ("Generate styled outfits", "Save outfit", "Toggle favorite"):
                    next(b for b in app.button if b.label == action).click().run()
                    self.assertFalse(app.exception)
                (record,) = saved_outfits.load_saved_outfits()
                self.assertTrue(record["favorite"])
                self.assertEqual(record["prompt"], "Internship interview")
                self.assertEqual(len(record["item_ids"]), 3)
