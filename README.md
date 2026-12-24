# ClosetAI · Outfit Stylist

A local wardrobe planner built with Python, Streamlit, OpenCV, NumPy and Pillow. Pick an occasion like a Rutgers game or an internship interview and compare outfits made from clothes you already own.

![An internship interview outfit ranked from six sample items. Color swatches stand in for personal photos.](docs/preview.png)

_An internship interview outfit ranked from six sample items. Color swatches stand in for personal photos._

## Run locally

Use Python 3.12. On macOS or Linux, run these commands from this folder.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py --server.address 127.0.0.1
```

Open [the local app](http://127.0.0.1:8501). Tesseract is an optional system dependency for reading garment text. On macOS it can be installed with `brew install tesseract`. The core workflow runs without API credentials.

## Try it

1. Add a top, bottoms and shoes using your own photos. Check the proposed colors, category, season and formality before saving.
2. Add another top with a different formality. Compare **business casual interview** with **running** under Outfits.
3. Read the subscores, save a look and mark it as a favorite.

For an example without personal photos, run `python -m unittest discover -s tests -v`. The Streamlit test creates temporary color swatches and exercises generation, saving and favoriting.

## Design decisions

[Image analysis](vision.py) samples foreground pixels, clusters colors and uses edge and texture features. Lighting and busy backgrounds can change the result. [Brand matching](brand_search.py) uses OCR and aliases. Treat brand matches as suggestions.

[Ranking](stylist.py) considers tops, bottoms and shoes with optional layers and accessories. Seven hand-weighted factors score color, style, season, formality, silhouette, layering and aesthetic. This is an explainable heuristic. The app does not train a model on your wardrobe.

For N scored combinations and K requested results, a bounded heap takes O(N log K) selection time and O(K) candidate space. Only finalists get explanations. Enumeration still grows with the product of category sizes. The tests compare the winners against a full sort, including ties.

## Privacy and limits

Use this as a single-user local app. Photos, filenames, saved prompts, recognized text and JSON records stay in this folder by default. Keep them out of Git. Back up your data before deleting items. Writes replace one JSON file at a time and do not coordinate multiple users.

Optional OpenAI analysis requires an API key and an explicit sidebar selection. It can send images, wardrobe descriptions and prompts to an external service. Online brand search is a separate button that can send recognized text to a configured provider. Leave both off for local use. Neither service is required for the tests.
