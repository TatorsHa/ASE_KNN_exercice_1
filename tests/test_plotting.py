import contextlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from plotting import plot_confusion_matrices


class PlottingTests(unittest.TestCase):
    def test_creates_default_plots_directory(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
            plot_confusion_matrices([[("Example", 1, np.eye(10, dtype=np.int64))]])
            self.assertTrue((Path("plots") / "confusion_matrices.png").is_file())

    def test_saves_png_for_single_and_multiple_rows(self):
        matrix = np.eye(10, dtype=np.int64)
        for rows in (1, 2):
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "matrices.png"
                matrices = [[("Example", k, matrix)] for k in range(1, rows + 1)]
                plot_confusion_matrices(matrices, path)
                with Image.open(path) as image:
                    self.assertEqual(image.format, "PNG")
                    self.assertGreater(image.width, 0)
                    self.assertGreater(image.height, 0)


if __name__ == "__main__":
    unittest.main()
