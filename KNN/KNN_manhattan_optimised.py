import numpy as np


class KNN_basic:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        return np.array([self.predict_single(x) for x in X])

    def predict_single(self, x):
        differences = self.X_train - x
        np.abs(differences, out=differences)
        distances = np.sum(differences, axis=1)

        if 0 < self.k < len(distances):
            indices = np.argpartition(distances, self.k - 1)[:self.k]
            cutoff = distances[indices[-1]]
            if not np.isfinite(cutoff) or np.count_nonzero(distances == cutoff) > 1:
                indices = np.argsort(distances)[:self.k]
        else:
            indices = np.argsort(distances)[:self.k]

        votes = np.bincount(self.y_train[indices])
        return np.argmax(votes)
