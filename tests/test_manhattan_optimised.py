import unittest

import numpy as np

from KNN.KNN_manhattan_basic import KNN_basic as Manhattan
from KNN.KNN_manhattan_optimised import KNN_basic as ManhattanOptimised


class ManhattanOptimisedTests(unittest.TestCase):
    def test_matches_original_for_ties_and_various_k(self):
        rng = np.random.default_rng(42)
        X_train = rng.integers(-3, 4, size=(50, 5))
        y_train = rng.integers(0, 4, size=50)
        X_test = rng.integers(-3, 4, size=(25, 5))
        for k in (1, 3, 5, 10, 15, 50, 60):
            with self.subTest(k=k):
                original = Manhattan(k=k)
                optimised = ManhattanOptimised(k=k)
                original.fit(X_train, y_train)
                optimised.fit(X_train, y_train)
                np.testing.assert_array_equal(
                    optimised.predict(X_test), original.predict(X_test)
                )


if __name__ == "__main__":
    unittest.main()
