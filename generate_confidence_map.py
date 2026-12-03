from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

import train_benchmark_unetpp_spine_cldice_stronger_512 as train
from unetpp_spine import UNetPPSpine


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path.cwd()

CHECKPOINT = (
    ROOT
    / "benchmark_models_512"
    / "unetpp_spine_cldice_stronger"
    / "best_unetpp_spine_topology_512.pth"
)

OUTPUT_DIR = CHECKPOINT.parent / "confidence_maps"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD VALIDATION DATA
# --------------------------------------------------

print("Loading validation dataset...")

_, val_records = train.load_split()

dataset = train.FilamentSpineDataset(val_records)

SAMPLE_INDEX = 0

sample = dataset[SAMPLE_INDEX]

image = sample["image"].unsqueeze(0).to(train.DEVICE)
image_name = Path(str(sample["name"])).stem

print("Selected image:", image_name)
print("Input shape:", image.shape)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

print("\nLoading trained model...")

model = UNetPPSpine(
    in_channels=1,
    base_channels=16
).to(train.DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=train.DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.eval()

print("Checkpoint loaded successfully.")


# --------------------------------------------------
# GENERATE CONFIDENCE MAP
# --------------------------------------------------

print("\nGenerating confidence map...")

with torch.no_grad():

    outputs = model(image)

    filament_logits, spine_logits = train.get_outputs(outputs)

    probabilities = torch.sigmoid(filament_logits)

    confidence_map = (
        probabilities[0, 0]
        .cpu()
        .numpy()
    )

    original_image = (
        image[0, 0]
        .cpu()
        .numpy()
    )


# --------------------------------------------------
# SAVE CONFIDENCE MAP
# --------------------------------------------------

confidence_path = (
    OUTPUT_DIR / f"{image_name}_confidence_map.png"
)

plt.figure(figsize=(8, 6))

plt.imshow(confidence_map, cmap="jet", vmin=0, vmax=1)

plt.colorbar(label="Filament probability")

plt.title("Solar Filament Confidence Map")

plt.axis("off")

plt.tight_layout()

plt.savefig(
    confidence_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# SAVE CONFIDENCE OVERLAY
# --------------------------------------------------

overlay_path = (
    OUTPUT_DIR / f"{image_name}_confidence_overlay.png"
)

plt.figure(figsize=(8, 6))

plt.imshow(original_image, cmap="gray")

plt.imshow(
    confidence_map,
    cmap="jet",
    alpha=0.45,
    vmin=0,
    vmax=1
)

plt.colorbar(label="Filament probability")

plt.title("Solar Filament Confidence Overlay")

plt.axis("off")

plt.tight_layout()

plt.savefig(
    overlay_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\nCONFIDENCE MAP GENERATED SUCCESSFULLY")

print("Minimum probability:", confidence_map.min())
print("Maximum probability:", confidence_map.max())
print("Mean probability:", confidence_map.mean())

print("\nSaved files:")
print(confidence_path)
print(overlay_path)