import csv
import math

from .models import DigitImage, InvalidRowError, ReviewRecord


class CSVHandler:
    EXPECTED_PIXELS = 64
    MIN_PIXEL = 0.0
    MAX_PIXEL = 16.0

    @staticmethod
    def _parse_optional_int(value):
        cleaned = (value or "").strip()
        if cleaned == "":
            return None
        try:
            return int(cleaned)
        except ValueError:
            return None

    @staticmethod
    def _validate_row(row, seen_ids):
        if not row:
            raise InvalidRowError("Empty row")

        image_id = row[0].strip()
        if not image_id:
            raise InvalidRowError("Invalid image ID")

        if image_id in seen_ids:
            raise InvalidRowError(f"Duplicate image ID {image_id}")

        pixel_strings = row[1:]
        if len(pixel_strings) != CSVHandler.EXPECTED_PIXELS:
            raise InvalidRowError(
                f"Expected {CSVHandler.EXPECTED_PIXELS} pixels, got {len(pixel_strings)}"
            )

        pixels = []
        for idx, raw_val in enumerate(pixel_strings):
            val_str = raw_val.strip()
            try:
                num = float(val_str)
            except ValueError:
                raise InvalidRowError(f"Non-numeric pixel {val_str} at pixel {idx}")

            if math.isnan(num) or math.isinf(num):
                raise InvalidRowError(f"Invalid pixel value {val_str} at pixel {idx}")

            if num < CSVHandler.MIN_PIXEL or num > CSVHandler.MAX_PIXEL:
                raise InvalidRowError(
                    f"Pixel value {num} out of range [0, 16] at pixel {idx}"
                )

            pixels.append(num)

        return DigitImage(image_id, pixels)

    def load_input_digits(self, filepath):
        valid_images = []
        rejected_rows = []
        seen_ids = set()

        with open(filepath, "r", newline="", encoding="utf-8") as file:
            reader = csv.reader(file)
            for row_number, row in enumerate(reader, start=1):
                if row_number == 1 and row and row[0].strip().lower() == "image_id":
                    continue

                raw_id = row[0].strip() if row else ""
                try:
                    digit_image = self._validate_row(row, seen_ids)
                    seen_ids.add(digit_image.image_id)
                    valid_images.append(digit_image)
                except InvalidRowError as error:
                    rejected_rows.append(
                        {
                            "row_number": row_number,
                            "image_id": raw_id if raw_id else "(none)",
                            "reason": str(error),
                        }
                    )
        return valid_images, rejected_rows

    def load_review_records(self, filepath):
        records = {}
        try:
            with open(filepath, "r", newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                for row in reader:
                    image_id = (row.get("image_id") or "").strip()
                    if not image_id:
                        continue

                    model_prediction = self._parse_optional_int(
                        row.get("model_prediction")
                    )
                    user_label = self._parse_optional_int(row.get("user_label"))
                    status = (row.get("status") or "pending").strip() or "pending"

                    records[image_id] = ReviewRecord(
                        image_id=image_id,
                        model_prediction=model_prediction,
                        user_label=user_label,
                        status=status,
                    )
        except FileNotFoundError:
            return {}

        return records

    def save_review_records(self, filepath, records):
        with open(filepath, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["image_id", "model_prediction", "user_label", "status"])
            for record in records.values():
                writer.writerow(record.to_csv_row())
