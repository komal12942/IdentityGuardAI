"""Generate the synthetic demo sample documents shipped in ``sample_documents/``.

Every file is drawn from scratch with Pillow. The cards say on their face that
they are synthetic test data, use an obviously fake name and document number,
and contain no real personal data. There are no ground-truth labels: a "clean"
sample is simply one with no deliberate edit, not a genuine identity document.

Usage (from the repository root, any Python with Pillow installed):

    python backend/scripts/make_sample_documents.py
    python backend/scripts/make_sample_documents.py --overwrite

The generated ``samples.json`` is what the backend serves at
``/api/v1/samples``.
"""

import argparse
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "sample_documents"

WIDTH, HEIGHT = 1000, 620

TITLE = "SYNTHETIC DEMO DOCUMENT"
SUBTITLE = "NOT A REAL IDENTITY DOCUMENT - GENERATED TEST DATA"

LINES = [
    ("Name", "SAMPLE PERSON"),
    ("Date of Birth", "01/01/1990"),
    ("Document No", "DEMO-0001"),
    ("Valid Until", "31/12/2030"),
    ("Address", "1 EXAMPLE STREET, DEMO CITY"),
]

FOOTER = "IdentityGuard AI test fixture. Contains no real personal data."

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
)


def load_font(size):
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def draw_base():
    image = Image.new("RGB", (WIDTH, HEIGHT), (247, 248, 250))
    draw = ImageDraw.Draw(image)

    draw.rectangle([0, 0, WIDTH - 1, HEIGHT - 1], outline=(120, 130, 145), width=4)
    draw.rectangle([0, 0, WIDTH - 1, 92], fill=(28, 41, 64))

    draw.text((32, 18), TITLE, font=load_font(34), fill=(255, 255, 255))
    draw.text((32, 60), SUBTITLE, font=load_font(17), fill=(255, 196, 120))

    # Placeholder photograph area (a grey box, not a person).
    draw.rectangle([40, 130, 290, 430], fill=(205, 210, 218), outline=(110, 120, 135), width=3)
    draw.text((96, 250), "PHOTO", font=load_font(34), fill=(90, 100, 115))
    draw.text((62, 296), "(no person)", font=load_font(20), fill=(90, 100, 115))

    for index, (label, value) in enumerate(LINES):
        y = 140 + index * 62
        draw.text((330, y), f"{label}:", font=load_font(24), fill=(60, 70, 85))
        draw.text((520, y), value, font=load_font(27), fill=(15, 20, 30))

    draw.line([(40, 470), (960, 470)], fill=(150, 160, 175), width=2)
    draw.text((40, 490), FOOTER, font=load_font(19), fill=(90, 100, 115))
    draw.text((40, 550), "Category: synthetic test data", font=load_font(19), fill=(90, 100, 115))

    return image


def save_jpeg(image, path, quality, size=None):
    if size is not None:
        image = image.resize(size, Image.LANCZOS)

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    path.write_bytes(buffer.getvalue())


def make_clean(image, path):
    save_jpeg(image, path, quality=92)


def make_phone_like(image, path):
    """Everyday phone-camera look: smaller, noisy, mildly tinted."""
    rng = random.Random(7)

    noisy = image.resize((900, int(900 * HEIGHT / WIDTH)), Image.LANCZOS)
    pixels = noisy.load()

    for _ in range(22000):
        x = rng.randrange(noisy.width)
        y = rng.randrange(noisy.height)
        r, g, b = pixels[x, y]
        delta = rng.randint(-26, 26)
        pixels[x, y] = (
            max(0, min(255, r + delta)),
            max(0, min(255, g + delta)),
            max(0, min(255, b + delta)),
        )

    noisy = ImageEnhance.Color(noisy).enhance(1.05)
    save_jpeg(noisy, path, quality=64)


def make_manipulated(image, path):
    """Replace the name/DOB area with a different tone and re-set text.

    This is a deliberate local edit: the pasted patch has its own compression
    history and a slightly different background tone, which is what the
    tampering indicators are meant to surface.
    """
    edited = image.copy()

    draw = ImageDraw.Draw(edited)
    draw.rectangle([330, 130, 960, 265], fill=(236, 238, 242))

    # Re-compress and soften only the edited band so the patch has its own
    # compression history, which is what the tampering indicators look at.
    patch = edited.crop((330, 130, 960, 265)).filter(
        ImageFilter.GaussianBlur(0.5)
    )
    edited.paste(patch, (330, 130))

    draw = ImageDraw.Draw(edited)
    draw.text((330, 140), "Name:", font=load_font(24), fill=(60, 70, 85))
    draw.text((520, 138), "SAMPLE PERSON B", font=load_font(25), fill=(25, 25, 30))
    draw.text((330, 202), "Date of Birth:", font=load_font(24), fill=(60, 70, 85))
    draw.text((520, 200), "02/02/1991", font=load_font(25), fill=(25, 25, 30))

    save_jpeg(edited, path, quality=90)


def make_low_light_blur(image, path):
    """Challenging capture: rotated, dark, blurred and noisy."""
    rng = random.Random(11)

    rotated = image.rotate(-6, resample=Image.BICUBIC, expand=True, fillcolor=(35, 38, 44))
    rotated = rotated.resize((980, int(980 * rotated.height / rotated.width)), Image.LANCZOS)
    rotated = ImageEnhance.Brightness(rotated).enhance(0.45)
    rotated = rotated.filter(ImageFilter.GaussianBlur(1.4))

    pixels = rotated.load()

    for _ in range(30000):
        x = rng.randrange(rotated.width)
        y = rng.randrange(rotated.height)
        r, g, b = pixels[x, y]
        delta = rng.randint(-30, 30)
        pixels[x, y] = (
            max(0, min(255, r + delta)),
            max(0, min(255, g + delta)),
            max(0, min(255, b + delta)),
        )

    save_jpeg(rotated, path, quality=70)


def make_heavy_compression(image, path):
    """Challenging input: resized down/up and crushed by JPEG."""
    small = image.resize((430, int(430 * HEIGHT / WIDTH)), Image.LANCZOS)
    restored = small.resize((WIDTH, HEIGHT), Image.BICUBIC)
    restored = restored.filter(ImageFilter.GaussianBlur(0.3))
    save_jpeg(restored, path, quality=22)


SAMPLES = [
    {
        "id": "synthetic-clean-01",
        "file": "synthetic_id_clean.jpg",
        "title": "Clean synthetic card",
        "category": "clean",
        "description": (
            "Straight, well-lit synthetic card with no deliberate edit. Use it "
            "as the baseline for the pipeline."
        ),
        "expected_observations": [
            "OCR should read most printed fields if Tesseract is installed.",
            "Tampering indicators should generally stay low.",
            "A low attack score here does not show the card is authentic: it "
            "is synthetic data.",
        ],
        "builder": make_clean,
    },
    {
        "id": "synthetic-phone-01",
        "file": "synthetic_id_phone.jpg",
        "title": "Phone-camera style",
        "category": "challenging",
        "description": (
            "Smaller, noisy, tinted and heavily JPEG-compressed, similar to a "
            "phone snapshot of a card."
        ),
        "expected_observations": [
            "OCR confidence is usually lower than on the clean sample.",
            "Compression and noise indicators may move without any real edit.",
        ],
        "builder": make_phone_like,
    },
    {
        "id": "synthetic-edited-01",
        "file": "synthetic_id_edited.jpg",
        "title": "Locally edited name and date of birth",
        "category": "manipulated",
        "description": (
            "The name and date-of-birth area was pasted over with a "
            "re-compressed patch and re-lettered. This is a synthetic edit made "
            "to exercise the tampering indicators, not a real forgery."
        ),
        "expected_observations": [
            "Tampering analysis should often report potential anomalies around "
            "the edited band, but it is not guaranteed and is not proof.",
            "OCR should read the edited values, which conflict with the footer "
            "and the rest of the card.",
        ],
        "builder": make_manipulated,
    },
    {
        "id": "synthetic-lowlight-01",
        "file": "synthetic_id_lowlight.jpg",
        "title": "Rotated, dark and blurred",
        "category": "challenging",
        "description": (
            "Skewed by six degrees, darkened, blurred and noisy. Designed to "
            "break OCR and to stress the preprocessing stage."
        ),
        "expected_observations": [
            "OCR may return partial text or none at all.",
            "Blur and noise will move image-quality indicators.",
        ],
        "builder": make_low_light_blur,
    },
    {
        "id": "synthetic-compressed-01",
        "file": "synthetic_id_compressed.jpg",
        "title": "Heavily compressed and downscaled",
        "category": "challenging",
        "description": (
            "Downscaled to 43 percent and re-encoded at JPEG quality 22, which "
            "produces strong blockiness and ringing."
        ),
        "expected_observations": [
            "Blockiness and edge indicators increase sharply.",
            "Text smaller than the compression artefacts is usually lost.",
        ],
        "builder": make_heavy_compression,
    },
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace sample files that already exist.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    base = draw_base()
    written = []

    for sample in SAMPLES:
        path = OUTPUT_DIR / sample["file"]

        if path.exists() and not args.overwrite:
            print(f"skip (exists): {path.relative_to(ROOT)}")
            written.append(path)
            continue

        sample["builder"](base, path)
        written.append(path)
        print(f"wrote: {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")

    manifest = {
        "collection": "IdentityGuard AI synthetic demo documents",
        "version": 1,
        "generated_by": "backend/scripts/make_sample_documents.py",
        "disclaimer": (
            "Every file in this folder was drawn from scratch for testing "
            "IdentityGuard AI. They are not real identity documents, they "
            "describe no real person, they contain no real personal data, and "
            "they carry no ground-truth label about authenticity. A 'clean' "
            "sample means no deliberate edit was applied; it does not mean the "
            "document is genuine."
        ),
        "labels": "none",
        "dataset": (
            "No FantasyID (or other real-document) image is redistributed "
            "here. The training and evaluation data stays in datasets/, which "
            "is not part of this collection."
        ),
        "samples": [
            {key: value for key, value in sample.items() if key != "builder"}
            for sample in SAMPLES
        ],
    }

    manifest_path = OUTPUT_DIR / "samples.json"

    if manifest_path.exists() and not args.overwrite:
        print(f"skip (exists): {manifest_path.relative_to(ROOT)}")
    else:
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"wrote: {manifest_path.relative_to(ROOT)}")

    print(f"done: {len(written)} sample files in {OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
