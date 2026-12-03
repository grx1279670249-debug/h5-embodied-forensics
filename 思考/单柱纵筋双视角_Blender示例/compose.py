"""将同一轮渲染出的六张原图排成可对照的中文图版。"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parent
FONT_DIR = Path("/usr/share/fonts/opentype/noto")
CASES = (("case_a", "场景 A"), ("case_b", "场景 B"))
VIEWS = (
    ("front", "正面初拍", "0°"),
    ("repeat", "原地重拍", "0°"),
    ("side", "侧面补拍", "+30°"),
)


def compose(directory=ROOT):
    images = []
    for case, _ in CASES:
        row = []
        for view, _, _ in VIEWS:
            path = directory / "images" / f"{case}_{view}.png"
            with Image.open(path) as raw:
                row.append(raw.convert("RGB"))
        images.append(row)

    photos = [photo for row in images for photo in row]
    native_width = max(photo.width for photo in photos)
    native_height = max(photo.height for photo in photos)
    scale = min(1, 1200 / native_width)
    width, height = round(native_width * scale), round(native_height * scale)
    unit = max(1, width / 680)
    padding = round(14 * unit)
    gutter = round(10 * unit)
    row_label = round(105 * unit)
    header = round(67 * unit)
    title_font = ImageFont.truetype(
        str(FONT_DIR / "NotoSansCJK-Bold.ttc"), round(32 * unit), index=2
    )
    annotation_font = ImageFont.truetype(
        str(FONT_DIR / "NotoSansCJK-Medium.ttc"), round(24 * unit), index=2
    )
    canvas = Image.new(
        "RGB",
        (2 * padding + row_label + 3 * width + 2 * gutter,
         padding + header + 2 * height + gutter + padding),
        "#f7f6f2",
    )
    draw = ImageDraw.Draw(canvas)
    for col, (_, title, angle) in enumerate(VIEWS):
        x = padding + row_label + col * (width + gutter)
        baseline = padding + header // 2
        draw.text((x, baseline), title, font=title_font, fill="#182b2c", anchor="lm")
        angle_x = x + draw.textlength(title, font=title_font) + round(14 * unit)
        draw.text((angle_x, baseline), angle, font=annotation_font, fill="#40635f", anchor="lm")

    for row, (_, label) in enumerate(CASES):
        y = padding + header + row * (height + gutter)
        draw.text(
            (padding + row_label // 2, y + height // 2),
            label, font=annotation_font, fill="#203936", anchor="mm",
        )
        for col, source in enumerate(images[row]):
            x = padding + row_label + col * (width + gutter)
            photo = ImageOps.contain(source, (width, height), Image.Resampling.LANCZOS)
            canvas.paste(photo, (x + (width - photo.width) // 2, y + (height - photo.height) // 2))

    output = directory / "对照图.png"
    canvas.save(output, dpi=(160, 160))
    return output


if __name__ == "__main__":
    print(compose())
