"""Build the thesis-figure gallery and the three-way camera comparison."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parent
PAPER = "#f7f6f2"
INK = "#20302d"
MUTED = "#45645f"


def font(size, bold=False):
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(face, size)


def read_image(path):
    with Image.open(path) as file:
        return ImageOps.exif_transpose(file).convert("RGB")


def contain(source, bounds):
    # Preserve original pixels when a small input cannot fill the available area.
    if source.width <= bounds[0] and source.height <= bounds[1]:
        return source.copy()
    return ImageOps.contain(source, bounds, Image.Resampling.LANCZOS)


def comparison(angle, reference_label):
    specs = (
        ("reference.png", "Published photograph", reference_label),
        ("matched.png", "Matched camera", "Blender"),
        ("side.png", f"Camera {angle:+g}°", "Blender"),
    )
    photos = [read_image(ROOT / filename) for filename, _, _ in specs]
    aspect = photos[0].width / photos[0].height
    cell_width = min(990, max(im.width for im in photos))
    cell_height = min(1080, round(cell_width / aspect))
    padding, gap, header, footer = 24, 14, 72, 26
    width = 2 * padding + len(photos) * cell_width + (len(photos) - 1) * gap
    height = padding + header + cell_height + footer
    sheet = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(sheet)
    title_size = min(39, max(22, int(cell_width * .047)))
    descriptor_size = max(15, int(title_size * .56))
    for n, (source, (_, title, detail)) in enumerate(zip(photos, specs)):
        x = padding + n * (cell_width + gap)
        draw.text((x, padding - 3), title, font=font(title_size, True), fill=INK)
        draw.text((x + 1, padding + title_size + 3), detail, font=font(descriptor_size), fill=MUTED)
        photo = ImageOps.contain(source, (cell_width, cell_height), Image.Resampling.LANCZOS)
        x += (cell_width - photo.width) // 2
        y = padding + header + (cell_height - photo.height) // 2
        sheet.paste(photo, (x, y))
    output = ROOT / "comparison.jpg"
    sheet.save(output, quality=95, subsampling=0, optimize=True)
    print(output, sheet.size)


def gallery():
    specs = (
        ("fig_3_4.png", "Figure 3.4", "Overlapping annotated regions"),
        ("fig_6_5.png", "Figure 6.5", "Predictions in an oblique photograph"),
        ("fig_6_6.png", "Figure 6.6", "A rebar-like object"),
    )
    photos = [read_image(ROOT / "figures" / name) for name, _, _ in specs]
    # One row per published figure keeps the paired panels of 6.5 and 6.6 together.
    photo_width = min(1330, max(p.width for p in photos))
    fitted = [contain(p, (photo_width, 740)) for p in photos]
    pad, gap, left = 22, 20, 176
    canvas = Image.new("RGB", (pad * 2 + left + photo_width,
                               pad * 2 + sum(p.height for p in fitted) + 2 * gap), PAPER)
    draw = ImageDraw.Draw(canvas)
    y = pad
    for (_, title, _), photo in zip(specs, fitted):
        draw.text((pad, y + 3), title, font=font(26, True), fill=INK)
        canvas.paste(photo, (pad + left + (photo_width - photo.width) // 2, y))
        y += photo.height + gap
    output = ROOT / "gallery.jpg"
    canvas.save(output, quality=94, subsampling=0, optimize=True)
    print(output, canvas.size)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    actions = args.add_subparsers(dest="action", required=True)
    compare = actions.add_parser("compare")
    compare.add_argument("--angle", type=float, default=30)
    compare.add_argument("--reference", default="Güleşmen, 2025")
    actions.add_parser("gallery")
    values = args.parse_args()
    if values.action == "compare":
        comparison(values.angle, values.reference)
    else:
        gallery()


if __name__ == "__main__":
    main()
