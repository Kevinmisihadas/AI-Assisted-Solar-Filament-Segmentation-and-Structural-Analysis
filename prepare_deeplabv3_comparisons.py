

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import repair_maskrcnn_deeplabv3_512 as repair


ROOT = Path(__file__).resolve().parent

OUTPUT_DIR = repair.DEEPLAB_PRED_DIR

def main():
    val_records = repair.resolve_validation_records()

    created = 0
    missing = 0

    for record in val_records:
        image_name = repair.normalize_name(
            record.get("image")
            or record.get("image_file")
            or record.get("image_filename")
            or record.get("image_name")
            or record.get("filename")
        )

        image_path = repair.find_file(
            repair.IMAGE_DIR,
            image_name,
        )

        if image_path is None:
            print(f"Missing input image: {image_name}")
            missing += 1
            continue

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None:
            print(f"Cannot read: {image_path}")
            missing += 1
            continue

        image = cv2.resize(
            image,
            (512, 512),
            interpolation=cv2.INTER_AREA,
        )

        image_id = image_path.stem
        mask_path = OUTPUT_DIR / f"{image_id}.png"

        if not mask_path.exists():
            print(f"Missing prediction mask: {mask_path.name}")
            missing += 1
            continue

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if mask is None:
            print(f"Cannot read mask: {mask_path.name}")
            missing += 1
            continue

        mask = cv2.resize(
            mask,
            (512, 512),
            interpolation=cv2.INTER_NEAREST,
        )

        # Save input image.
        Image.fromarray(image).save(
            OUTPUT_DIR / f"{image_id}_input.png"
        )

        # Overlay predicted filament in green.
        overlay = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2RGB,
        )

        selected = mask > 0
        overlay[selected] = (
            0.4 * overlay[selected]
            + 0.6 * np.array([0, 255, 0])
        ).astype(np.uint8)

        Image.fromarray(overlay).save(
            OUTPUT_DIR / f"{image_id}_overlay.png"
        )

        # Keep the existing prediction mask unchanged.
        created += 1

    print("\nDeepLabV3 comparison preparation complete.")
    print(f"Input/overlay pairs created: {created}")
    print(f"Skipped: {missing}")
    print(f"Folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
