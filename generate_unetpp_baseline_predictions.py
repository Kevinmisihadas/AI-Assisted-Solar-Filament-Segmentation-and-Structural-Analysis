

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

import train_benchmark_unetpp_512 as train
from unetpp_spine import UNetPPSpine


ROOT = Path(__file__).resolve().parent

CHECKPOINT = (
    ROOT / "benchmark_models_512"
    / "unetpp_baseline"
    / "best_unetpp_baseline_512.pth"
)

OUTPUT_DIR = (
    ROOT / "benchmark_models_512"
    / "unetpp_baseline"
    / "predictions"
)

THRESHOLD = 0.5
BATCH_SIZE = 2


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT}"
        )

    # Load the same validation split used by the benchmark.
    _, val_records = train.load_split()

    # Resolve filenames in the same order as the validation dataset.
    dataset = train.BenchmarkDataset(val_records)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = UNetPPSpine(
        in_channels=1,
        base_channels=16,
    ).to(device)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Validation images: {len(dataset)}")

    saved = 0
    index = 0

    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)

            filament_logits, _ = model(images)
            probabilities = torch.sigmoid(
                filament_logits
            ).cpu().numpy()

            images_np = images.cpu().numpy()

            for i in range(images_np.shape[0]):
                image_path, _ = dataset.items[index]
                image_id = image_path.stem

                input_image = np.clip(
                    images_np[i, 0] * 255,
                    0,
                    255,
                ).astype(np.uint8)

                mask = (
                    probabilities[i, 0] >= THRESHOLD
                ).astype(np.uint8) * 255

                # Save the input image.
                Image.fromarray(input_image).save(
                    OUTPUT_DIR / f"{image_id}_input.png"
                )

                # Save the binary segmentation.
                Image.fromarray(mask).save(
                    OUTPUT_DIR / f"{image_id}_segmentation.png"
                )

                # Overlay the predicted filament in green.
                overlay = cv2.cvtColor(
                    input_image,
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

                index += 1
                saved += 1

            print(f"Processed {saved}/{len(dataset)} images")

    print("\nPrediction generation complete.")
    print(f"Prediction sets saved: {saved}")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
