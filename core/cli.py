import matplotlib.pyplot as plt


class CLI:
    def __init__(self, manager, knn_model, rejected_rows):
        self.manager = manager
        self.knn_model = knn_model
        self.rejected_rows = rejected_rows

    def show_startup_info(self):
        print("=" * 55)
        print(" Handwritten Digit Review Workbench (8x8 Digits)")
        print("=" * 55)

        if self.knn_model.is_available:
            print(
                f"KNN Model Status: Ready (Test Accuracy: {self.knn_model.accuracy:.2f}%)"
            )
        else:
            print("KNN Model Status: Unavailable (Manual labeling mode)")
            if self.knn_model.error_message:
                print(f"Reason          : {self.knn_model.error_message}")

        summary = self.manager.get_summary()
        print(f"Valid Images    : {summary['total']}")
        print(f"Rejected Rows   : {len(self.rejected_rows)}")
        print("=" * 55)

        if self.rejected_rows:
            self.show_rejected_rows()

    def show_rejected_rows(self):
        print("\n--- Rejected Input Rows ---")
        if not self.rejected_rows:
            print("No rejected rows. All input rows are valid.")
            return
        for item in self.rejected_rows:
            print(
                f"Row {item['row_number']} | ID: {item['image_id']} | Reason: {item['reason']}"
            )

    def show_progress(self):
        summary = self.manager.get_summary()
        print("\n--- Review Summary ---")
        print(f"Total Valid Images : {summary['total']}")
        print(f"Accepted           : {summary['accepted']}")
        print(f"Corrected          : {summary['corrected']}")
        print(f"Manual (No Model)  : {summary['manual']}")
        print(f"Skipped            : {summary['skipped']}")
        print(f"Pending            : {summary['pending']}")

        print("\n--- Saved Review Records ---")
        print(
            f"{'Image ID':<12} | {'Model Pred':<10} | {'User Label':<10} | {'Status':<10}"
        )
        print("-" * 52)
        for img in self.manager.valid_images:
            rec = self.manager.get_record(img.image_id)
            pred_str = (
                "-" if rec.model_prediction is None else str(rec.model_prediction)
            )
            label_str = "-" if rec.user_label is None else str(rec.user_label)
            print(
                f"{rec.image_id:<12} | {pred_str:<10} | {label_str:<10} | {rec.status:<10}"
            )

    def _display_image(self, digit_image, model_prediction):
        grid = digit_image.to_grid()
        pred_text = "Unavailable" if model_prediction is None else str(model_prediction)

        plt.figure(figsize=(4, 4))
        plt.imshow(grid, cmap="gray_r", vmin=0, vmax=16)
        plt.title(f"ID: {digit_image.image_id} | Model Suggestion: {pred_text}")
        plt.axis("off")
        plt.show()

    def _review_single_image(self, digit_image):
        record = self.manager.get_record(digit_image.image_id)
        pred_text = (
            "Unavailable"
            if record.model_prediction is None
            else str(record.model_prediction)
        )

        print(f"\nReviewing Image ID : {digit_image.image_id}")
        print(f"Current Status       : {record.status}")
        print(f"Model Suggestion     : {pred_text}")
        print("Displaying image... Close the Matplotlib window to enter your choice.")

        self._display_image(digit_image, record.model_prediction)

        while True:
            if record.model_prediction is not None:
                prompt = "[a] Accept [c] Correct [s] Skip [v] View again [q] Pause: "
            else:
                prompt = "[c] Enter label [s] Skip [v] View again [q] Pause: "

            choice = input(prompt).strip().lower()

            if choice == "a":
                if record.model_prediction is None:
                    print(
                        "Model suggestion is unavailable. Use 'c' to enter a label manually."
                    )
                    continue
                self.manager.accept_prediction(digit_image.image_id)
                print(f"Saved: Accepted digit {record.model_prediction}.")
                return True

            elif choice == "c":
                raw_label = input("Enter digit (0-9): ").strip()
                try:
                    digit = int(raw_label)
                    self.manager.set_manual_label(digit_image.image_id, digit)
                    print(f"Saved: Label set to {digit} (status: {record.status}).")
                    return True
                except ValueError as error:
                    print(f"Invalid input: {error}")

            elif choice == "s":
                self.manager.skip_image(digit_image.image_id)
                print("Skipped for now.")
                return True

            elif choice == "v":
                self._display_image(digit_image, record.model_prediction)

            elif choice == "q":
                print("Progress saved. Returning to main menu.")
                return False

            else:
                print("Invalid choice. Please try again.")

    def run_review_session(self):
        unreviewed = self.manager.get_unreviewed_images()
        if not unreviewed:
            print("\nAll valid images have already been reviewed.")
            return

        print(f"\nStarting review session ({len(unreviewed)} images remaining)...")
        for digit_image in unreviewed:
            should_continue = self._review_single_image(digit_image)
            if not should_continue:
                break

    def start(self):
        self.show_startup_info()
        while True:
            print("\nMain Menu:")
            print("1. Start / Resume Review")
            print("2. Show Progress & Results")
            print("3. Show Rejected Input Rows")
            print("4. Exit")

            option = input("Select an option (1-4): ").strip()

            if option == "1":
                self.run_review_session()
            elif option == "2":
                self.show_progress()
            elif option == "3":
                self.show_rejected_rows()
            elif option == "4":
                self.manager.save_progress()
                print("All progress saved. Goodbye!")
                break
            else:
                print("Invalid option. Please enter 1, 2, 3, or 4.")
