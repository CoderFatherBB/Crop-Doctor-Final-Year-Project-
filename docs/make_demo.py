"""Draw a synthetic illustration to exercise the image-preview UI."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


if __name__ == "__main__":
    image = Image.new("RGB", (880, 560), "#eff4df")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((26, 26, 854, 534), radius=28, outline="#b6cfae", width=3)
    draw.polygon([(438, 448), (267, 363), (235, 275), (277, 174), (413, 207), (506, 143), (626, 214), (647, 318), (568, 408)], fill="#448063")
    draw.line([(438, 467), (448, 326), (476, 190)], fill="#bad49c", width=12)
    for end in [(288, 247), (282, 327), (370, 389), (580, 225), (612, 309), (562, 388)]:
        draw.line([(446, min(end[1] + 45, 414)), end], fill="#bad49c", width=6)
    draw.text((62, 66), "SYNTHETIC GRAPE LEAF", font=ImageFont.load_default(size=29), fill="#234633")
    image.save(Path(__file__).with_name("synthetic-leaf.png"), optimize=True)
