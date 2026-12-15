from collections.abc import Sequence
from time import perf_counter

import numpy as np

from KNN.KNN_eucl_basic import KNN_basic as EuclideanBasic
from KNN.KNN_eucl_optimised import KNN_basic as EuclideanOptimised
from KNN.KNN_manhattan_basic import KNN_basic as Manhattan
from KNN.KNN_manhattan_optimised import KNN_basic as ManhattanOptimised
from plotting import plot_confusion_matrices
from preprocessing import X_train, y_train, X_test, y_test


def main(k_values: Sequence[int] = (1, 3, 5, 10, 15)) -> None:
    if not k_values or any(
        not isinstance(k, int) or isinstance(k, bool) or k < 1 or k > len(X_train)
        for k in k_values
    ):
        raise ValueError(f"provide k values as integers between 1 and {len(X_train)}")

    models = [
        ("Euclidean basic", EuclideanBasic),
        ("Euclidean optimised", EuclideanOptimised),
        ("Manhattan", Manhattan),
        ("Manhattan optimised", ManhattanOptimised),
    ]

    matrices = []
    for k in k_values:
        row = []
        for name, model_class in models:
            model = model_class(k=k)
            start = perf_counter()
            model.fit(X_train, y_train)
            predictions = model.predict(X_test[:1000])
            elapsed = perf_counter() - start
            accuracy = np.mean(predictions == y_test[:1000])
            confusion_matrix = np.zeros((10, 10), dtype=np.int64)
            np.add.at(confusion_matrix, (y_test[:1000], predictions), 1)

            print(f"{name} (k={k}): Accuracy: {accuracy * 100:.2f}%, Runtime: {elapsed:.3f} s")
            row.append((name, k, confusion_matrix))
        matrices.append(row)

    plot_confusion_matrices(matrices)


if __name__ == "__main__":
    main([1, 3, 5, 10, 15])
