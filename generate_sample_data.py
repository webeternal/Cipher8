import csv

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def create_sample_csv(filename="sample_digits.csv"):
    digits = load_digits()
    _, X_test, _, _ = train_test_split(
        digits.data, digits.target, test_size=0.2, random_state=42, shuffle=True
    )

    header = ["image_id"] + [f"p{i}" for i in range(64)]
    
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        
        for i in range(8):
            image_id = f"img_{i + 1:03d}"
            pixels = [int(val) for val in X_test[i]]
            writer.writerow([image_id] + pixels)
            
        writer.writerow(["bad_count", 0, 5, 12, 8, 3, 0, 1, 4, 9, 2])
        
        out_of_range = [int(val) for val in X_test[8]]
        out_of_range[5] = 25
        writer.writerow(["bad_range"] + out_of_range)
        
        duplicate_pixels = [int(val) for val in X_test[9]]
        writer.writerow(["img_001"] + duplicate_pixels)
        
        non_numeric = [int(val) for val in X_test[10]]
        non_numeric[10] = "abc"
        writer.writerow(["bad_type"] + non_numeric)
        
    print(f"Sample dataset created: {filename}")
    
if __name__ == "__main__":
    create_sample_csv()
