from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Prediction folder

PREDICTIONS_DIR = (
    Path(__file__).resolve().parent
    / "benchmark_models_512"
    / "maskrcnn"
    / "predictions"
)
# Output folder for combined images
OUTPUT_DIR = PREDICTIONS_DIR / "combined"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Panel titles
TITLES = ["Input Image", "Overlay", "Segmentation"]


def load_image(path):
    """Open an image and convert it to RGB."""
    return Image.open(path).convert("RGB")


def combine_images(input_path, overlay_path, segmentation_path, output_path):
    """Combine input, overlay and segmentation horizontally."""

    images = [
        load_image(input_path),
        load_image(overlay_path),
        load_image(segmentation_path),
    ]

    # Resize all panels to the same dimensions
    panel_width = max(image.width for image in images)
    panel_height = max(image.height for image in images)

    resized_images = [
        image.resize((panel_width, panel_height))
        for image in images
    ]

    header_height = 45
    spacing = 12

    total_width = 3 * panel_width + 4 * spacing
    total_height = panel_height + header_height + 2 * spacing

    # White background similar to the provided example
    canvas = Image.new(
        "RGB",
        (total_width, total_height),
        "white"
    )

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=20)

    for index, image in enumerate(resized_images):
        x = spacing + index * (panel_width + spacing)
        y = header_height + spacing

        # Center the title above each panel
        title_box = draw.textbbox((0, 0), TITLES[index], font=font)
        title_width = title_box[2] - title_box[0]

        title_x = x + (panel_width - title_width) // 2

        draw.text(
            (title_x, 12),
            TITLES[index],
            fill="black",
            font=font
        )

        canvas.paste(image, (x, y))

    canvas.save(output_path)


# Find input images and their matching overlay and segmentation files
input_files = sorted(PREDICTIONS_DIR.glob("*_input.png"))

combined_count = 0
skipped_count = 0

for input_path in input_files:
    image_id = input_path.name.removesuffix("_input.png")

    overlay_path = PREDICTIONS_DIR / f"{image_id}_overlay.png"
    segmentation_path = PREDICTIONS_DIR / f"{image_id}.png"

    if not overlay_path.exists() or not segmentation_path.exists():
        print(f"Skipping {image_id}: missing matching files")
        skipped_count += 1
        continue

    output_path = OUTPUT_DIR / f"{image_id}_comparison.png"

    combine_images(
        input_path,
        overlay_path,
        segmentation_path,
        output_path
    )

    combined_count += 1
    print(f"Created: {output_path}")

print(f"\nCompleted: {combined_count} combined images")
print(f"Skipped: {skipped_count} images")
print(f"Output folder: {OUTPUT_DIR}")