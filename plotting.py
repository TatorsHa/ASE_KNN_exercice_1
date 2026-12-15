from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray


def plot_confusion_matrices(
    matrices: list[list[tuple[str, int, NDArray[np.int64]]]],
    output_path: str | Path = Path("plots") / "confusion_matrices.png",
) -> None:
    figure = Figure(figsize=(4.5 * len(matrices[0]), 3.8 * len(matrices)), layout="constrained")
    axes = figure.subplots(len(matrices), len(matrices[0]), squeeze=False)
    maximum = max(matrix.max() for row in matrices for _, _, matrix in row)

    for row_index, row in enumerate(matrices):
        for column_index, (name, k, matrix) in enumerate(row):
            ax = axes[row_index, column_index]
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
            ax.set_title(f"{name} (k={k})")
            ax.set_xlabel("Predicted digit")
            ax.set_ylabel("Actual digit")
            ax.set_xticks(range(10))
            ax.set_yticks(range(10))
            for actual in range(10):
                for predicted in range(10):
                    count = matrix[actual, predicted]
                    color = "white" if count > maximum / 2 else "black"
                    ax.text(predicted, actual, str(count), ha="center", va="center",
                            color=color, fontsize=7)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
