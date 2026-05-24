import os
import cv2
import csv
import argparse

from app.camera import Camera
from vision.hand_tracker import HandTracker
from features.landmark_extractor import LandmarkExtractor
from vision.preprocessing import normalize_landmarks


def collect_samples(label, output_path, samples):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    camera = Camera()
    tracker = HandTracker()
    extractor = LandmarkExtractor()

    camera.start()

    collected = 0

    with open(output_path, mode="a", newline="") as file:
        writer = csv.writer(file)

        while collected < samples:
            frame = camera.read()
            if frame is None:
                break

            results = tracker.detect(frame)
            frame = tracker.draw_landmarks(frame, results)

            landmarks = extractor.extract_single_hand(results)

            cv2.putText(
                frame,
                f"Letra: {label} | Muestras: {collected}/{samples}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Presiona ESPACIO para guardar | Q para salir",
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.imshow("Recolector LSC", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord(" ") and landmarks is not None:
                normalized = normalize_landmarks(landmarks)
                row = list(normalized) + [label]
                writer.writerow(row)
                collected += 1

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", default="datasets/custom/lsc_letters.csv")
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()

    collect_samples(args.label, args.output, args.samples)
