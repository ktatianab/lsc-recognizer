import cv2

from app.camera import Camera
from vision.hand_tracker import HandTracker
from features.landmark_extractor import LandmarkExtractor
from vision.preprocessing import normalize_landmarks


WINDOW_NAME = "LSC Recognizer"
EXIT_KEYS = {ord("q"), 27}


def window_was_closed(window_name):
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def main():
    camera = Camera()
    tracker = HandTracker()
    extractor = LandmarkExtractor()

    try:
        camera.start()
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            frame = camera.read()
            if frame is None:
                break

            results = tracker.detect(frame)
            frame = tracker.draw_landmarks(frame, results)

            landmarks = extractor.extract_single_hand(results)

            if landmarks is not None:
                normalized = normalize_landmarks(landmarks)
                cv2.putText(
                    frame,
                    f"Landmarks detectados: {len(normalized)}",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in EXIT_KEYS or window_was_closed(WINDOW_NAME):
                break
    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
