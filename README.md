# Handwritten digit review workbench

A Python command-line tool for inspecting 8x8 handwritten digit images stored in CSV files. It uses a scikit-learn k-nearest neighbors (KNN) classifier to suggest a digit for each image, displays the image in Matplotlib, and lets you accept, correct, or skip predictions across multiple sessions.

## What it does

- Reads 64-pixel grayscale images (values 0 to 16) from an input CSV file without modifying it.
- Validates every row for missing IDs, duplicate IDs, wrong pixel counts, non-numeric values, and out-of-range numbers. It reports bad rows with their row number and reason, and still loads valid rows.
- Trains a `KNeighborsClassifier` (`n_neighbors=5`) on scikit-learn's `load_digits` dataset with an 80/20 train/test split, then prints the test accuracy at startup.
- Shows each 8x8 image in Matplotlib next to the model's suggestion. From the terminal, you can accept (`a`), enter a manual label (`c`), skip (`s`), view the image again (`v`), or pause (`q`).
- Saves progress to `review_results.csv` after every choice, with `model_prediction` and `user_label` in separate columns. Reopening the program resumes with the unreviewed images and leaves confirmed labels untouched.
- Switches to manual labeling if `scikit-learn` is not installed or if you set `enabled=False` in `main.py`.

## Project layout

```text
.
├── main.py                  # Entry point
├── generate_sample_data.py  # Creates sample_digits.csv with valid and broken rows
├── requirements.txt
└── core/
    ├── __init__.py
    ├── models.py            # DigitImage, ReviewRecord, InvalidRowError
    ├── csv_handler.py       # CSV reading, row validation, and state persistence
    ├── knn_model.py         # KNN training, test evaluation, and predictions
    ├── manager.py           # Review state and session merging
    └── cli.py               # Terminal menu and Matplotlib display
```

## Requirements

- Python 3
- `numpy`
- `matplotlib`
- `scikit-learn`

Install the dependencies:

```bash
pip install -r requirements.txt
```

## How to run

1. Create a sample dataset (`sample_digits.csv`) with 8 valid images and 4 broken rows:

```bash
python generate_sample_data.py
```

2. Run the app:

```bash
python main.py
```

Close each Matplotlib window after checking the image to enter your choice in the terminal. The program writes results to `review_results.csv` in the project directory.

## Input and output format

The input CSV (`sample_digits.csv`) starts with a header row (`image_id,p0,...,p63`) followed by rows with a unique `image_id` and 64 numbers from 0 to 16.

The output CSV (`review_results.csv`) has four columns: `image_id`, `model_prediction`, `user_label`, and `status`. Status values are `pending`, `accepted`, `corrected`, `manual`, or `skipped`.