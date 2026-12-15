import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

import main


class MainTests(unittest.TestCase):
    def test_compares_all_models_for_each_k(self):
        output = io.StringIO()
        with (
            patch.object(main, "X_train", np.array([[3., 0.], [2., 2.]])),
            patch.object(main, "y_train", np.array([0, 1])),
            patch.object(main, "X_test", np.array([[0., 0.]])),
            patch.object(main, "y_test", np.array([0])),
            patch.object(main, "plot_confusion_matrices") as plot,
            contextlib.redirect_stdout(output),
        ):
            main.main([1, 2])

        text = output.getvalue()
        lines = [line for line in text.splitlines() if "Runtime:" in line]
        self.assertEqual(len(lines), 8)
        self.assertIn("Euclidean basic (k=1): Accuracy: 0.00%", lines[0])
        self.assertIn("Euclidean optimised (k=1): Accuracy: 0.00%", lines[1])
        self.assertIn("Manhattan (k=1): Accuracy: 100.00%", lines[2])
        self.assertIn("Manhattan optimised (k=1): Accuracy: 100.00%", lines[3])
        self.assertTrue(all("k=2" in line for line in lines[4:]))
        self.assertEqual(len(text.splitlines()), 8)
        self.assertEqual(
            [[(name, k) for name, k, _ in row] for row in plot.call_args.args[0]],
            [[("Euclidean basic", k), ("Euclidean optimised", k), ("Manhattan", k),
              ("Manhattan optimised", k)]
             for k in (1, 2)],
        )

    def test_confusion_matrix_counts_actual_and_predicted_digits(self):
        output = io.StringIO()
        with (
            patch.object(main, "X_train", np.array([[3., 0.], [2., 2.]])),
            patch.object(main, "y_train", np.array([0, 1])),
            patch.object(main, "X_test", np.array([[0., 0.], [0., 0.], [3., 0.]])),
            patch.object(main, "y_test", np.array([0, 1, 1])),
            patch.object(main, "plot_confusion_matrices") as plot,
            contextlib.redirect_stdout(output),
        ):
            main.main([1])

        matrix = plot.call_args.args[0][0][0][2]
        expected = np.zeros((10, 10), dtype=int)
        expected[0, 1] = 1
        expected[1, 0] = 1
        expected[1, 1] = 1
        np.testing.assert_array_equal(matrix, expected)

    def test_rejects_out_of_range_k(self):
        for k_values in ([0], [3], []):
            with (
                self.subTest(k_values=k_values),
                patch.object(main, "X_train", np.zeros((2, 2))),
                self.assertRaisesRegex(ValueError, "integers between 1 and 2"),
            ):
                main.main(k_values)


if __name__ == "__main__":
    unittest.main()
