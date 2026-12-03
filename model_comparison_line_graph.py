
import numpy as np
import matplotlib.pyplot as plt

# Model names
models = [
    "Proposed",
    "UNet++ Baseline",
    "UNet++ Spine",
    "Attention U-Net",
    "UNeXt",
    "Mask R-CNN",
    "DeepLabV3"
]

# Evaluation metrics
metrics = ["Dice", "IoU", "Precision", "Recall", "MCC", "Kappa"]

# Values from the final comparison table
scores = np.array([
    [0.7247, 0.5485, 0.7009, 0.7161, 0.7072, 0.7072],
    [0.6834, 0.5191, 0.7112, 0.6578, 0.6828, 0.6822],
    [0.6927, 0.5299, 0.6830, 0.7027, 0.6915, 0.6915],
    [0.6906, 0.5274, 0.7551, 0.6362, 0.6920, 0.6895],
    [0.6751, 0.5096, 0.7368, 0.6230, 0.6763, 0.6739],
    [0.0079, 0.0040, 0.0040, 0.0000, 0.0000, 0.0000],
    [0.5605, 0.3893, 0.5181, 0.6103, 0.5605, 0.5586]
])

# Create line graph
plt.figure(figsize=(13, 7))

for i, metric in enumerate(metrics):
    plt.plot(
        models,
        scores[:, i],
        marker="o",
        linewidth=2,
        markersize=6,
        label=metric
    )

plt.title(
    "Performance Comparison of Segmentation Models",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Segmentation Models", fontsize=12)
plt.ylabel("Metric Score", fontsize=12)

plt.xticks(rotation=25, ha="right")
plt.ylim(0, 0.85)

plt.grid(True, linestyle="--", alpha=0.4)
plt.legend(title="Evaluation Metrics", ncol=3)

plt.tight_layout()

# Save at publication quality
plt.savefig(
    "model_comparison_line_graph.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Line graph saved as model_comparison_line_graph.png")
