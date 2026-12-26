import numpy as np


class InvalidRowError(Exception):
    def __init__(self, message):
        super().__init__(message)


class DigitImage:
    def __init__(self, image_id, pixels):
        self.image_id = image_id
        self.pixels = pixels

    def to_grid(self):
        return np.array(self.pixels).reshape(8, 8)


class ReviewRecord:
    def __init__(
        self, image_id, model_prediction=None, user_label=None, status="pending"
    ):
        self.image_id = image_id
        self.model_prediction = model_prediction
        self.user_label = user_label
        self.status = status

    def is_reviewed(self):
        return self.status in ("accepted", "corrected", "manual")

    def to_csv_row(self):
        pred_str = "" if self.model_prediction is None else str(self.model_prediction)
        label_str = "" if self.user_label is None else str(self.user_label)
        return [self.image_id, pred_str, label_str, self.status]
