import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. MODEL COMPARISON DATA
# ============================================================

models = [
    "UNet++ + Spine + cDice (Proposed)",
    "UNet++ Baseline",
    "UNet++ + Spine",
    "Attention U-Net",
    "UNeXt",
    "Mask R-CNN",
    "DeepLabV3"
]

metrics = ["Dice", "IoU", "Precision", "Recall", "MCC", "Kappa"]

# Values taken from the final unified model comparison table
scores = np.array([
    [0.7247, 0.5485, 0.7009, 0.7161, 0.7072, 0.7072],
    [0.6834, 0.5191, 0.7112, 0.6578, 0.6828, 0.6822],
    [0.6927, 0.5299, 0.6830, 0.7027, 0.6915, 0.6915],
    [0.6906, 0.5274, 0.7551, 0.6362, 0.6920, 0.6895],
    [0.6751, 0.5096, 0.7368, 0.6230, 0.6763, 0.6739],
    [0.0079, 0.0040, 0.0040, 0.0000, 0.0000, 0.0000],
    [0.5605, 0.3893, 0.5181, 0.6103, 0.5605, 0.5586]
])

# Output image settings
DPI = 300


# ============================================================
# 2. GROUPED BAR CHART
# ============================================================

def create_grouped_bar_chart():

    x = np.arange(len(models))
    width = 0.13

    fig, ax = plt.subplots(figsize=(15, 7))

    for i, metric in enumerate(metrics):
        positions = x + (i - 2.5) * width

        ax.bar(
            positions,
            scores[:, i],
            width,
            label=metric
        )

    ax.set_title(
        "Comparison of Evaluation Metrics Across Segmentation Models",
        fontsize=15,
        fontweight="bold",
        pad=18
    )

    ax.set_xlabel("Segmentation Models", fontsize=12)
    ax.set_ylabel("Metric Score", fontsize=12)

    ax.set_xticks(x)
    ax.set_xticklabels(
        models,
        rotation=25,
        ha="right"
    )

    ax.set_ylim(0, 0.85)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    ax.legend(
        title="Evaluation Metrics",
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30)
    )

    fig.tight_layout()

    fig.savefig(
        "grouped_bar_chart.png",
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print("Saved: grouped_bar_chart.png")


# ============================================================
# 3. RANKED DICE SCORE CHART
# ============================================================

def create_dice_chart():

    dice_scores = scores[:, 0]

    # Sort models from lowest to highest Dice score
    order = np.argsort(dice_scores)

    sorted_models = [models[i] for i in order]
    sorted_scores = dice_scores[order]

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(
        sorted_models,
        sorted_scores
    )

    ax.set_title(
        "Dice Score Comparison Across Segmentation Models",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("Dice Score", fontsize=12)
    ax.set_xlim(0, 0.80)

    ax.grid(axis="x", linestyle="--", alpha=0.3)

    # Display scores at the end of each bar
    for bar, value in zip(bars, sorted_scores):

        ax.text(
            value + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4f}",
            va="center",
            fontsize=10
        )

    fig.tight_layout()

    fig.savefig(
        "ranked_dice_comparison.png",
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print("Saved: ranked_dice_comparison.png")


# ============================================================
# 4. MODEL PERFORMANCE HEATMAP
# ============================================================

def create_performance_heatmap():

    fig, ax = plt.subplots(figsize=(11, 6))

    heatmap = ax.imshow(
        scores,
        aspect="auto",
        cmap="YlGnBu",
        vmin=0,
        vmax=0.8
    )

    ax.set_title(
        "Performance Heatmap of Segmentation Models",
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(metrics)

    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models)

    # Display numerical values inside each cell
    for i in range(len(models)):
        for j in range(len(metrics)):

            value = scores[i, j]

            ax.text(
                j,
                i,
                f"{value:.4f}",
                ha="center",
                va="center",
                fontsize=9,
                color="black"
            )

    colorbar = fig.colorbar(heatmap, ax=ax)
    colorbar.set_label("Metric Score", fontsize=11)

    fig.tight_layout()

    fig.savefig(
        "model_performance_heatmap.png",
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    print("Saved: model_performance_heatmap.png")


# ============================================================
# 5. GENERATE ALL THREE VISUALIZATIONS
# ============================================================

if __name__ == "__main__":

    create_grouped_bar_chart()

    create_dice_chart()

    create_performance_heatmap()

    print("\nAll visualizations generated successfully!")