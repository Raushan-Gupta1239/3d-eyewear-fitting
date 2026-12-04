import cv2
import mediapipe as mp
import numpy as np
import json
import math
import matplotlib.pyplot as plt
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# -------------------------------------------------------------
# 1. LOCAL WEBCAM INTERFACE (Replaces Colab JavaScript)
# -------------------------------------------------------------
def take_photo(filename='face_capture.jpg'):
    """
    Opens a live window showing your webcam.
    Press SPACEBAR to capture the photo.
    Press ESC to cancel.
    """
    # 0 is usually the built-in webcam. Change to 1 or 2 if using an external camera.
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

        # Mirror the frame for a natural preview experience
        preview = cv2.flip(frame, 1)

        # Overlay text guides on the live feed
        cv2.putText(preview, "Press SPACE to Capture | ESC to Exit", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow('VS Code 3D Scan Webcam', frame) #instead of frame we can also use preview to show the mirrored version

        key = cv2.waitKey(1) & 0xFF
        
        # Spacebar pressed
        if key == 32: 
            # Save the mirrored frame so landmarks align with your perspective
            cv2.imwrite(filename, preview)
            print(f"✅ Photo captured and saved as '{filename}'")
            break
        # ESC pressed
        elif key == 27: 
            filename = None
            break

    cap.release()
    cv2.destroyAllWindows()
    return filename

# -------------------------------------------------------------
# 2. FACIAL ERGONOMICS & METRIC ENGINE
# -------------------------------------------------------------
class FacialErgonomicsScannerLocal:
    def __init__(self):
        # Configure MediaPipe FaceLandmarker
        base_options = python.BaseOptions(
            model_asset_path="face_landmarker.task"
        )
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False, 
            output_facial_transformation_matrixes=False, 
            num_faces=1,
            min_face_detection_confidence=0.6
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self.HUMAN_IRIS_DIAMETER_MM = 11.7

    def _euclidean_dist(self, p1, p2):
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def process_image(self, img_path):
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

        face_landmarks = detection_result.face_landmarks[0]
        landmarks = []
        for lm in face_landmarks:
            landmarks.append((int(lm.x * w), int(lm.y * h), lm.z * w))

        # --- Metric Scale Extraction ---
        left_iris_px = self._euclidean_dist(landmarks[469], landmarks[471])
        right_iris_px = self._euclidean_dist(landmarks[474], landmarks[476])
        avg_iris_px = (left_iris_px + right_iris_px) / 2.0

        if avg_iris_px == 0:
            print("❌ Unable to resolve iris diameter cleanly.")
            return None, None

        mm_per_pixel = self.HUMAN_IRIS_DIAMETER_MM / avg_iris_px

        # --- Ergonomic Dimension Calculations ---
        # 1. Pupillary Distance (PD)
        pd_px = self._euclidean_dist(landmarks[468], landmarks[473])
        pd_mm = pd_px * mm_per_pixel

        # 2. Temple Width 
        temple_px = self._euclidean_dist(landmarks[234], landmarks[454])
        temple_width_mm = temple_px * mm_per_pixel

        # 3. Nose Bridge Width 
        bridge_px = self._euclidean_dist(landmarks[193], landmarks[417])
        bridge_width_mm = bridge_px * mm_per_pixel

        measurements = {
            "pd_mm": round(pd_mm, 2),
            "temple_width_mm": round(temple_width_mm, 2),
            "bridge_width_mm": round(bridge_width_mm, 2),
            "scale_factor_mm_px": round(mm_per_pixel, 4)
        }

        # --- Visual Annotation ---
        annotated_img = rgb_image.copy()

        # Draw PD (Cyan)
        cv2.line(annotated_img, landmarks[468][:2], landmarks[473][:2], (0, 255, 255), 3)
        cv2.circle(annotated_img, landmarks[468][:2], 4, (255, 0, 0), -1)
        cv2.circle(annotated_img, landmarks[473][:2], 4, (255, 0, 0), -1)

        # Draw Temple Width (Green)
        cv2.line(annotated_img, landmarks[234][:2], landmarks[454][:2], (0, 255, 0), 3)

        # Draw Bridge (Magenta)
        cv2.line(annotated_img, landmarks[193][:2], landmarks[417][:2], (255, 0, 255), 3)

        return measurements, annotated_img

# -------------------------------------------------------------
# 3. RUN LOCAL PIPELINE
# -------------------------------------------------------------
if __name__ == "__main__":
    captured_file = take_photo()

    if captured_file:
        scanner = FacialErgonomicsScannerLocal()
        measurements, annotated_img = scanner.process_image(captured_file)

        if measurements:
            # Save to JSON locally in your project folder
            with open('measurements.json', 'w') as f:
                json.dump(measurements, f, indent=4)

            print("\n" + "="*45)
            print("✅ METRICS EXTRACTED SUCCESSFULLY:")
            print("="*45)
            print(f"🔹 Pupillary Distance (PD) : {measurements['pd_mm']} mm")
            print(f"🔹 Temple / Face Width     : {measurements['temple_width_mm']} mm")
            print(f"🔹 Nose Bridge Width       : {measurements['bridge_width_mm']} mm")
            print(f"🔹 Metric Resolution       : {measurements['scale_factor_mm_px']} mm/pixel")
            print("="*45)
            print("📁 Saved output locally to 'measurements.json'")

            # Render plotting window (will open up an active popup window on your computer)
            plt.figure("Ergonomic 3D Facial Mapping", figsize=(10, 8))
            plt.imshow(annotated_img)
            plt.title("Ergonomic 3D Facial Mapping & Optometric Alignment", fontsize=14, fontweight='bold')
            plt.axis('off')
            plt.show()
