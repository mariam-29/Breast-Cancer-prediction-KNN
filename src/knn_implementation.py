import numpy as np
from collections import Counter


def ecludean(x1, x2):
    return np.sqrt(np.sum((x1 - x2) ** 2))


class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, x, y):
        self.X_train = x
        self.y_train = y

    def predict(self, X):
        predicted_labels = [self._predict(x) for x in X]
        return np.array(predicted_labels)

    def _predict(self, x):
        # Compute distances
        distances = [ecludean(x, x_train) for x_train in self.X_train]

        # Get the indices of the k nearest neighbors
        knn_indices = np.argsort(distances)[:self.k]

        # Get the corresponding labels of the nearest neighbors
        knn_labels = [self.y_train[i] for i in knn_indices]

        # Vote for the most common label among the neighbors
        most_common = Counter(knn_labels).most_common(1)

        return most_common[0][0]  # Return the most common label
