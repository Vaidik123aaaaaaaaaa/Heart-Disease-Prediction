
import numpy as np


class DecisionTreeScratch:

    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    # Step 1: Calculate Gini Impurity manually
    def gini(self, y):

        if len(y) == 0:
            return 0

        classes = np.unique(y)
        impurity = 1.0

        for cls in classes:
            probability = np.sum(y == cls) / len(y)
            impurity -= probability ** 2

        return impurity

    # Step 2: Find the best split
    def best_split(self, X, y):

        best_gini = float("inf")
        best_feature = None
        best_threshold = None

        n_samples, n_features = X.shape

        for feature in range(n_features):

            values = np.unique(X[:, feature])

            # Create thresholds between unique values
            thresholds = (
                values[:-1] + values[1:]
            ) / 2

            for threshold in thresholds:

                left_mask = X[:, feature] <= threshold
                right_mask = X[:, feature] > threshold

                y_left = y[left_mask]
                y_right = y[right_mask]

                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                # Calculate weighted Gini
                weighted_gini = (
                    len(y_left) / n_samples * self.gini(y_left)
                    +
                    len(y_right) / n_samples * self.gini(y_right)
                )

                if weighted_gini < best_gini:

                    best_gini = weighted_gini
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold, best_gini

    # Step 3: Recursive tree building
    def build_tree(self, X, y, depth=0):

        # Stop conditions
        if (
            len(np.unique(y)) == 1
            or depth >= self.max_depth
            or len(y) < self.min_samples_split
        ):

            majority_class = np.bincount(
                y.astype(int)
            ).argmax()

            return {
                "leaf": True,
                "prediction": majority_class
            }

        feature, threshold, gini_value = self.best_split(X, y)

        # If no valid split
        if feature is None:

            majority_class = np.bincount(
                y.astype(int)
            ).argmax()

            return {
                "leaf": True,
                "prediction": majority_class
            }

        left_mask = X[:, feature] <= threshold
        right_mask = X[:, feature] > threshold

        # Recursive calls
        left_subtree = self.build_tree(
            X[left_mask],
            y[left_mask],
            depth + 1
        )

        right_subtree = self.build_tree(
            X[right_mask],
            y[right_mask],
            depth + 1
        )

        return {
            "leaf": False,
            "feature": feature,
            "threshold": threshold,
            "gini": gini_value,
            "left": left_subtree,
            "right": right_subtree
        }

    # Step 4: Train the tree
    def fit(self, X, y):

        self.tree = self.build_tree(X, y)

    # Step 5: Predict one row
    def predict_one(self, row, node=None):

        if node is None:
            node = self.tree

        if node["leaf"]:
            return node["prediction"]

        feature = node["feature"]
        threshold = node["threshold"]

        if row[feature] <= threshold:

            return self.predict_one(
                row,
                node["left"]
            )

        else:

            return self.predict_one(
                row,
                node["right"]
            )

    # Step 6: Predict multiple rows
    def predict(self, X):

        predictions = []

        for row in X:

            prediction = self.predict_one(row)

            predictions.append(prediction)

        return np.array(predictions)

    # Step 7: Print decision paths
    def print_tree(self, node=None, depth=0, feature_names=None):

        if node is None:
            node = self.tree

        indent = "  " * depth

        if node["leaf"]:

            print(
                indent,
                "Predict:",
                node["prediction"]
            )

            return

        feature = node["feature"]
        threshold = node["threshold"]

        if feature_names is not None:
            feature_name = feature_names[feature]
        else:
            feature_name = f"Feature_{feature}"

        print(
            indent,
            f"{feature_name} <= {threshold:.2f}"
        )

        print(indent, "LEFT:")

        self.print_tree(
            node["left"],
            depth + 1,
            feature_names
        )

        print(indent, "RIGHT:")

        self.print_tree(
            node["right"],
            depth + 1,
            feature_names
        )
