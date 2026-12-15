import numpy as np

class KNN_basic:

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predictions = []

        for x in X:
            prediction = self.predict_single(x)
            predictions.append(prediction)

        return np.array(predictions)

    def predict_single(self, x):

        # Calculate Euclidean distances. We removed the sqrt to save some computing time, as it doesnt matter for comparing values
        distances = np.sum((self.X_train - x) ** 2, axis=1)

        # Find the indices of the k closest samples and get their samples, then count how often each label occurs
        indices = np.argpartition(distances, self.k - 1)[:self.k]
        labels = self.y_train[indices]
        votes = np.bincount(labels)

        # Return the most frequent label
        return np.argmax(votes)