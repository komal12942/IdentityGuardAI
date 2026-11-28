"""Generate a synthetic sample ID card image for manual testing."""

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1000, 620


def load_font(size):
    for path in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


image = Image.new("RGB", (WIDTH, HEIGHT), "white")
draw = ImageDraw.Draw(image)

draw.rectangle([10, 10, WIDTH - 10, HEIGHT - 10], outline="black", width=4)

title_font = load_font(44)
body_font = load_font(36)

draw.text((50, 40), "SAMPLE IDENTITY CARD (SYNTHETIC)", fill="black", font=title_font)

lines = [
    "Name: Asha Verma",
    "Date of Birth: 14/03/1995",
    "Gender: Female",
    "ID No: X1234567",
    "Issue Date: 01/06/2020",
    "Expiry Date: 31/05/2030",
]

y = 150
for line in lines:
    draw.text((50, y), line, fill="black", font=body_font)
    y += 70

image.save("sample_id.jpg", format="JPEG", quality=92)
print("Saved sample_id.jpg")