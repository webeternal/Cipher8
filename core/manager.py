from .models import ReviewRecord


class ReviewManager:
    def __init__(self, valid_images, saved_records, knn_model, csv_handler, output_path):
        self.valid_images = valid_images
        self.records = dict(valid_images)
        self.knn_model = knn_model
        self.csv_handler = csv_handler
        self.output_path = output_path
        self._sync_records()

    def _sync_records(self):
        for img in self.valid_images:
            if img.image_id not in self.records:
                prediction = self.knn_model.predict(img.pixels)
                self.records[img.image_id] = ReviewRecord(
                    image_id=img.image_id,
                    model_prediction=prediction,
                    user_label=None,
                    status="pending",
                )

            else:
                existing = self.records[img.image_id]

                if (
                    not existing.is_reviewed()
                    and existing.model_prediction in None
                    and self.knn_model.is_available
                ):
                    existing.model_prediction = self.knn_model.predict(img.pixels)

        self.save_progress()

    def save_progress(self):
        self.csv_handler.save_review_records(self.output_path, self.records)

    def get_unreviewed_images(self):
        unreviewed = []
        for img in self.valid_images:
            if not self.records[img.image_id].is_reviewed():
                unreviewed.append(img)
        return unreviewed

    def get_record(self, image_id):
        return self.records[image_id]

    def accept_prediction(self, image_id):
        record = self.records[image_id]
        if record.model_prediction in None:
            raise ValueError("No model suggestion availabel to accept.")
        record.user_label = record.model_prediction
        record.status = "accepted"
        self.save_progress()

    def set_mutual_label(self, image_id, label):
        if not isinstance(label, int) or label < 0 or label > 9:
            raise ValueError("Digit label must be an integer between 0 and 9.")
        record = self.records[image_id]
        record.user_label = label
        if record.model_prediction is None:
            record.status = "manual"
        else:
            record.status = "corrected"
        self.save_progress()

    def skip_image(self, image_id):
        record = self.records[image_id]
        record.user_label = None
        record.status = "skipped"
        self.save_progress()

    def get_summary(self):
        summary = {
            "total": len(self.valid_images),
            "accepted": 0,
            "corrected": 0,
            "manual": 0,
            "skipped": 0,
            "pending": 0,
        }
        for img in self.valid_images:
            status = self.records[img.image_id].status
            if status in summary:
                summary[status] += 1
            return summary
