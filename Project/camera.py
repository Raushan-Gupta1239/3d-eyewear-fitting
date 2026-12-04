import argparse
import json
import math
import os
import sys
import threading

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
DEFAULT_IMAGE_PATH = os.path.join(BASE_DIR, "face_capture.jpg")
DEFAULT_METRICS_PATH = os.path.join(BASE_DIR, "measurements.json")
DEFAULT_LANDMARKS_PATH = os.path.join(BASE_DIR, "face_landmarks.json")
HUMAN_IRIS_DIAMETER_MM = 11.7


def _euclidean_dist(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def compute_measurements_from_landmarks(norm_landmarks, width, height):
    """Calculate calibrated optometric measurements from normalized 478 MediaPipe landmarks."""
    if not norm_landmarks or len(norm_landmarks) < 478:
        return None, None

    landmarks = []
    serialized_landmarks = []
    for lm in norm_landmarks:
        if isinstance(lm, dict):
            lx = float(lm["x"])
            ly = float(lm["y"])
            lz = float(lm.get("z", 0.0))
        else:
            lx = float(lm.x)
            ly = float(lm.y)
            lz = float(lm.z)
        serialized_landmarks.append({"x": lx, "y": ly, "z": lz})
        landmarks.append((int(lx * width), int(ly * height), lz * width))

    # Metric scale extraction via average horizontal iris diameter (~11.7 mm)
    left_iris_px = _euclidean_dist(landmarks[469], landmarks[471])
    right_iris_px = _euclidean_dist(landmarks[474], landmarks[476])
    avg_iris_px = (left_iris_px + right_iris_px) / 2.0

    if avg_iris_px < 1.0:
        eye_corner_px = _euclidean_dist(landmarks[33], landmarks[263])
        if eye_corner_px < 1.0:
            print("❌ Unable to resolve iris or eye-corner landmarks cleanly.")
            return None, None
        mm_per_pixel = 65.0 / eye_corner_px
    else:
        mm_per_pixel = HUMAN_IRIS_DIAMETER_MM / avg_iris_px

    pd_px = _euclidean_dist(landmarks[468], landmarks[473])
    temple_px = _euclidean_dist(landmarks[234], landmarks[454])
    bridge_px = _euclidean_dist(landmarks[193], landmarks[417])

    measurements = {
        "pd_mm": round(pd_px * mm_per_pixel, 2),
        "temple_width_mm": round(temple_px * mm_per_pixel, 2),
        "bridge_width_mm": round(bridge_px * mm_per_pixel, 2),
        "scale_factor_mm_px": round(mm_per_pixel, 4),
    }

    with open(DEFAULT_LANDMARKS_PATH, "w", encoding="utf-8") as f:
        json.dump(serialized_landmarks, f)

    with open(DEFAULT_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(measurements, f, indent=4)

    return measurements, landmarks


# -------------------------------------------------------------
# 1. LOCAL WEBCAM INTERFACE (Desktop only)
# -------------------------------------------------------------
def take_photo(filename=DEFAULT_IMAGE_PATH):
    """Opens a local webcam window. Press SPACEBAR to capture, ESC to cancel."""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Error: Could not access the webcam. Check your camera permissions.")
        return None

    print("\n📸 Webcam Active!")
    print("👉 Press [SPACEBAR] to capture your face.")
    print("👉 Press [ESC] to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame.")
            break

        preview = cv2.flip(frame, 1)
        cv2.putText(
            preview,
            "Press SPACE to Capture | ESC to Exit",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.imshow("VS Code 3D Scan Webcam", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 32:
            cv2.imwrite(filename, preview)
            print(f"✅ Photo captured and saved as '{filename}'")
            break
        elif key == 27:
            filename = None
            break

    cap.release()
    cv2.destroyAllWindows()
    return filename


# -------------------------------------------------------------
# 2. FACIAL ERGONOMICS & METRIC ENGINE (Lazy MediaPipe import)
# -------------------------------------------------------------
class FacialErgonomicsScannerLocal:
    def __init__(self, model_path=MODEL_PATH):
        import mediapipe as mp  # noqa: F401
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.45,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self.HUMAN_IRIS_DIAMETER_MM = HUMAN_IRIS_DIAMETER_MM

    def _euclidean_dist(self, p1, p2):
        return _euclidean_dist(p1, p2)

    def process_image(self, img_path):
        import mediapipe as mp

        image_bgr = cv2.imread(img_path)
        if image_bgr is None:
            print(f"❌ Error: Could not read image file {img_path}")
            return None, None

        h, w, _ = image_bgr.shape
        rgb_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        detection_result = self.detector.detect(mp_image)

        if not detection_result.face_landmarks:
            print("❌ No face detected. Please ensure good lighting and look straight.")
            return None, None

        measurements, landmarks = compute_measurements_from_landmarks(
            detection_result.face_landmarks[0], w, h
        )
        if not measurements:
            return None, None

        annotated_img = rgb_image.copy()
        cv2.line(annotated_img, landmarks[468][:2], landmarks[473][:2], (0, 255, 255), 3)
        cv2.circle(annotated_img, landmarks[468][:2], 4, (255, 0, 0), -1)
        cv2.circle(annotated_img, landmarks[473][:2], 4, (255, 0, 0), -1)
        cv2.line(annotated_img, landmarks[234][:2], landmarks[454][:2], (0, 255, 0), 3)
        cv2.line(annotated_img, landmarks[193][:2], landmarks[417][:2], (255, 0, 255), 3)

        return measurements, annotated_img


def is_headless():
    if os.environ.get("HEADLESS") == "1" or os.environ.get("RENDER"):
        return True
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        return True
    return False


_scanner_instance = None
_scanner_lock = threading.Lock()


def get_scanner():
    """Return a cached, thread-safe FacialErgonomicsScannerLocal instance."""
    global _scanner_instance
    with _scanner_lock:
        if _scanner_instance is None:
            _scanner_instance = FacialErgonomicsScannerLocal()
        return _scanner_instance


def _print_metrics_summary(measurements):
    print("\n" + "=" * 45)
    print("✅ METRICS EXTRACTED SUCCESSFULLY:")
    print("=" * 45)
    print(f"🔹 Pupillary Distance (PD) : {measurements['pd_mm']} mm")
    print(f"🔹 Temple / Face Width     : {measurements['temple_width_mm']} mm")
    print(f"🔹 Nose Bridge Width       : {measurements['bridge_width_mm']} mm")
    print(f"🔹 Metric Resolution       : {measurements['scale_factor_mm_px']} mm/pixel")
    print("=" * 45)
    print(f"📁 Saved output to '{DEFAULT_METRICS_PATH}'")


def run_capture(image_path=DEFAULT_IMAGE_PATH, headless=True, norm_landmarks=None):
    """Extract measurements using browser landmarks (if supplied) or server MediaPipe."""
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        print(f"❌ Error: Could not read image file {image_path}")
        return None, None

    h, w, _ = image_bgr.shape

    if norm_landmarks:
        measurements, _ = compute_measurements_from_landmarks(norm_landmarks, w, h)
        if not measurements:
            return None, None
        _print_metrics_summary(measurements)
        return measurements, None

    scanner = get_scanner()
    with _scanner_lock:
        measurements, annotated_img = scanner.process_image(str(image_path))

    if not measurements:
        return None, None

    _print_metrics_summary(measurements)

    if not headless and annotated_img is not None:
        import matplotlib.pyplot as plt

        plt.figure("Ergonomic 3D Facial Mapping", figsize=(10, 8))
        plt.imshow(annotated_img)
        plt.title("Ergonomic 3D Facial Mapping & Optometric Alignment", fontsize=14, fontweight="bold")
        plt.axis("off")
        plt.show()

    return measurements, annotated_img


def main():
    parser = argparse.ArgumentParser(description="Facial ergonomics scanner")
    parser.add_argument(
        "--image",
        default=None,
        help="Path to an existing face image (skips local OpenCV webcam window).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable matplotlib GUI popup window.",
    )
    args = parser.parse_args()

    headless = args.headless or is_headless()

    if args.image:
        captured_file = args.image
    elif headless:
        if os.path.exists(DEFAULT_IMAGE_PATH):
            captured_file = DEFAULT_IMAGE_PATH
        else:
            print("❌ No face image found. Capture or upload an image in the browser first.")
            sys.exit(1)
    else:
        captured_file = take_photo(DEFAULT_IMAGE_PATH)

    if not captured_file:
        print("❌ Capture cancelled or failed.")
        sys.exit(1)

    measurements, _ = run_capture(captured_file, headless=headless)
    if not measurements:
        sys.exit(1)


if __name__ == "__main__":
    main()
