


from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import repair_maskrcnn_deeplabv3_512 as repair

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "benchmark_models_512"
    / "maskrcnn"
    / "predictions"
)

IMAGE_SIZE = 512


def main():
    records = repair.resolve_validation_records()

    created = 0
    missing = 0

    for record in records:
        image_path = record["image_path"]
        image_id = Path(record["image_name"]).stem

        # Load the original input image
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            print(f"Cannot read input image: {image_path}")
            missing += 1
            continue

        image = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA,
        )

        # Find the existing Mask R-CNN prediction
        mask_path = OUTPUT_DIR / f"{image_id}.png"

        if not mask_path.exists():
            print(f"Missing prediction: {mask_path.name}")
            missing += 1
            continue

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if mask is None:
            print(f"Cannot read prediction: {mask_path.name}")
            missing += 1
            continue

        mask = cv2.resize(
            mask,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST,
        )

        # Save the input image
        Image.fromarray(image).save(
            OUTPUT_DIR / f"{image_id}_input.png"
        )

        # Create a green segmentation overlay
        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        selected = mask > 0

        overlay[selected] = (
            0.4 * overlay[selected]
            + 0.6 * np.array([0, 255, 0])
        ).astype(np.uint8)

        Image.fromarray(overlay).save(
            OUTPUT_DIR / f"{image_id}_overlay.png"
        )

        created += 1

    print("\nMask R-CNN comparison preparation complete.")
    print(f"Input/overlay pairs created: {created}")
    print(f"Skipped: {missing}")
    print(f"Folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()