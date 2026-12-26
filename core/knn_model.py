import numpy as np

try:
    from sklearn.datasets import load_digits
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class DigitKNNModel:
    def __init__(self, n_neighbors=5, test_size=0.2, random_state=42, enabled=True):
        self.n_neighbors = n_neighbors
        self.test_size = test_size
        self.random_state = random_state
        self.enabled = enabled
        self.model = None
        self.is_available = False
        self.accuracy = None
        self.error_message = None

    def train_and_evaluate(self):
        if not self.enabled:
            self.is_available = False
            self.error_message = "Model disabled."
            return

        if not SKLEARN_AVAILABLE:
            self.is_available = False
            self.error_message = "scikit-learn is not installed."
            return

        try:
            digits = load_digits()
            X = digits.data
            y = digits.target

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=self.test_size,
                random_state=self.random_state,
                shuffle=True,
            )

            self.model = KNeighborsClassifier(n_neighbors=self.n_neighbors)
            self.model.fit(X_train, y_train)

            y_pred = self.model.predict(X_test)
            self.accuracy = accuracy_score(y_test, y_pred) * 100
            self.is_available = True
            self.error_message = None
        except Exception as error:
            self.model = None
            self.is_available = False
            self.accuracy = None
            self.error_message = str(error)

    def predict(self, pixels):
        if not self.is_available or self.model is None:
            return None
        try:
            sample = np.array(pixels, dtype=float).reshape(1, -1)
            prediction = self.model.predict(sample)[0]
            return int(prediction)
        except Exception:
            return None
