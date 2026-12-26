from core import CLI, CSVHandler, DigitKNNModel, ReviewManager


def main():
    input_file = "sample_digits.csv"
    output_file = "review_results.csv"

    io_handler = CSVHandler()

    try:
        valid_images, rejected_rows = io_handler.load_input_digits(input_file)
    except FileNotFoundError:
        print(f"Error: Input file '{input_file}' not found.")
        print("Run 'python generate_sample_data.py' first to create a sample dataset.")
        return
    except Exception as error:
        print(f"Unexpected error while reading '{input_file}': {error}")
        return

    knn_model = DigitKNNModel(
        n_neighbors=5, test_size=0.2, random_state=42, enabled=True
    )
    knn_model.train_and_evaluate()

    saved_records = io_handler.load_review_records(output_file)

    manager = ReviewManager(
        valid_images=valid_images,
        saved_records=saved_records,
        knn_model=knn_model,
        csv_handler=io_handler,
        output_path=output_file,
    )

    cli = CLI(manager=manager, knn_model=knn_model, rejected_rows=rejected_rows)
    cli.start()


if __name__ == "__main__":
    main()
