import os
import cv2
import csv
import argparse

from vision.hand_tracker import HandTracker
from features.landmark_extractor import LandmarkExtractor
from vision.preprocessing import normalize_landmarks


def process_dataset(input_dir, output_csv):
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    tracker = HandTracker(static_image_mode=True)
    extractor = LandmarkExtractor()

    with open(output_csv, mode="w", newline="") as file:
        writer = csv.writer(file)

        for label in os.listdir(input_dir):
            label_dir = os.path.join(input_dir, label)

            if not os.path.isdir(label_dir):
                continue

            print(f"Procesando clase: {label}")

            for image_name in os.listdir(label_dir):
                image_path = os.path.join(label_dir, image_name)

                frame = cv2.imread(image_path)

                if frame is None:
                    continue

                results = tracker.detect(frame)
                landmarks = extractor.extract_single_hand(results)

                if landmarks is None:
                    continue

                normalized = normalize_landmarks(landmarks)
                row = list(normalized) + [label]
                writer.writerow(row)

    print(f"Dataset procesado guardado en: {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="datasets/processed/lsc_letters.csv")
    args = parser.parse_args()

    process_dataset(args.input, args.output)