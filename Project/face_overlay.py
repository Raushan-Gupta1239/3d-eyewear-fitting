import os
import math
import json
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_PATH = BASE_DIR / "face_capture.jpg"
METRICS_PATH = BASE_DIR / "measurements.json"
LANDMARKS_PATH = BASE_DIR / "face_landmarks.json"
MODEL_PATH = BASE_DIR / "face_landmarker.task"
OUTPUT_PATH = BASE_DIR / "custom_fitted_face.jpg"


# ============================================================
# 2. FACE LANDMARK DETECTION AND 2D FRAME OVERLAY
# ============================================================

def render_cad_frame_on_face(
    image_path=IMAGE_PATH,
    metrics_path=METRICS_PATH,
    model_path=MODEL_PATH,
    output_path=OUTPUT_PATH,
    landmarks_path=LANDMARKS_PATH,
    show_plot=True
):
    image_path = Path(image_path)
    metrics_path = Path(metrics_path)
    model_path = Path(model_path)
    output_path = Path(output_path)
    landmarks_path = Path(landmarks_path)

    # --------------------------------------------------------
    # Check required files
    # --------------------------------------------------------

    if not image_path.exists():
        raise FileNotFoundError(
            f"Face image not found: {image_path}\n"
            "Run camera.py first and capture a face."
        )

    # Metrics are optional for this pixel-based overlay.
    metrics = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as file:
            metrics = json.load(file)
        print(f"Loaded facial metrics: {metrics}")
    else:
        print(
            "Warning: measurements.json not found. "
            "The 2D overlay can still use detected pixel landmarks."
        )

    # --------------------------------------------------------
    # Load image
    # --------------------------------------------------------

    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(
            f"OpenCV could not read the image: {image_path}"
        )

    height, width = image_bgr.shape[:2]

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # Load cached browser landmarks or run MediaPipe FaceLandmarker
    # --------------------------------------------------------

    landmarks = None
    if landmarks_path.exists():
        try:
            with open(landmarks_path, "r", encoding="utf-8") as file:
                cached_landmarks = json.load(file)
            if isinstance(cached_landmarks, list) and len(cached_landmarks) >= 478:
                landmarks = np.array([
                    [
                        int(float(lm["x"]) * width),
                        int(float(lm["y"]) * height),
                        float(lm.get("z", 0.0)) * width
                    ]
                    for lm in cached_landmarks
                ])
                print(f"Loaded {len(landmarks)} cached facial landmarks.")
        except Exception as cache_err:
            print(f"Warning: could not read cached landmarks ({cache_err}); falling back to detector.")
            landmarks = None

    if landmarks is None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found: {model_path}\n"
                "Place face_landmarker.task beside this script."
            )

        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except OSError as os_err:
            raise RuntimeError(
                "Server-side MediaPipe could not load system graphics libraries "
                f"({os_err}). Re-capture or upload a photo from the browser so landmarks are saved client-side."
            ) from os_err

        base_options = python.BaseOptions(
            model_asset_path=str(model_path)
        )

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.45
        )

        detector = vision.FaceLandmarker.create_from_options(options)

        try:
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=image_rgb
            )

            detection_result = detector.detect(mp_image)

        finally:
            detector.close()

        if not detection_result.face_landmarks:
            raise RuntimeError(
                "No face detected. Try a front-facing image with good lighting."
            )

        face_landmarks = detection_result.face_landmarks[0]

        if len(face_landmarks) < 478:
            raise RuntimeError(
                f"Expected at least 478 landmarks, received {len(face_landmarks)}."
            )

        # Convert normalized coordinates to image pixels.
        landmarks = np.array([
            [
                int(lm.x * width),
                int(lm.y * height),
                float(lm.z * width)
            ]
            for lm in face_landmarks
        ])

    # --------------------------------------------------------
    # Extract important landmarks
    # --------------------------------------------------------

    left_pupil = landmarks[468][:2].astype(float)
    right_pupil = landmarks[473][:2].astype(float)

    nose_bridge = landmarks[168][:2].astype(float)

    left_temple = landmarks[234][:2].astype(float)
    right_temple = landmarks[454][:2].astype(float)

    # --------------------------------------------------------
    # Calculate face roll and pixel dimensions
    # --------------------------------------------------------

    delta_y = right_pupil[1] - left_pupil[1]
    delta_x = right_pupil[0] - left_pupil[0]

    angle_deg = math.degrees(
        math.atan2(delta_y, delta_x)
    )

    eye_center_dist_px = np.linalg.norm(
        right_pupil - left_pupil
    )

    if eye_center_dist_px < 1:
        raise RuntimeError("Could not calculate the distance between pupils.")

    # These are visualization proportions, not physical CAD dimensions.
    rim_width_px = max(20, int(eye_center_dist_px * 0.85))
    rim_height_px = max(15, int(rim_width_px * 0.65))
    wall_px = max(2, int(rim_width_px * 0.09))

    # --------------------------------------------------------
    # Prepare overlay
    # --------------------------------------------------------

    overlay = image_rgb.copy()

    frame_color = (0, 225, 255)
    glass_tint = (0, 180, 216)

    # Separate tint layer to keep the frame outlines crisp.
    tint_layer = image_rgb.copy()

    def make_rotated_rim(center_point):
        rectangle = (
            (float(center_point[0]), float(center_point[1])),
            (rim_width_px, rim_height_px),
            angle_deg
        )

        points = cv2.boxPoints(rectangle).astype(np.int32)

        cv2.fillPoly(
            tint_layer,
            [points],
            glass_tint
        )

        cv2.drawContours(
            overlay,
            [points],
            contourIdx=0,
            color=frame_color,
            thickness=wall_px,
            lineType=cv2.LINE_AA
        )

    # Draw lens tint, then blend it gently with the original image.
    make_rotated_rim(left_pupil)
    make_rotated_rim(right_pupil)

    tinted_image = cv2.addWeighted(
        tint_layer,
        0.15,
        image_rgb,
        0.85,
        0
    )

    # Draw crisp frame outlines on top of tint.
    overlay = tinted_image.copy()

    for pupil in (left_pupil, right_pupil):
        rectangle = (
            (float(pupil[0]), float(pupil[1])),
            (rim_width_px, rim_height_px),
            angle_deg
        )
        points = cv2.boxPoints(rectangle).astype(np.int32)

        cv2.drawContours(
            overlay,
            [points],
            0,
            frame_color,
            wall_px,
            cv2.LINE_AA
        )

    # --------------------------------------------------------
    # Draw bridge between inner rim edges
    # --------------------------------------------------------

    angle_rad = math.radians(angle_deg)

    horizontal_unit = np.array([
        math.cos(angle_rad),
        math.sin(angle_rad)
    ])

    bridge_start = (
        left_pupil + horizontal_unit * (rim_width_px / 2.0)
    ).astype(int)

    bridge_end = (
        right_pupil - horizontal_unit * (rim_width_px / 2.0)
    ).astype(int)

    # Use detected nose bridge landmark to gently shape the bridge.
    bridge_control = nose_bridge.astype(int)

    cv2.line(
        overlay,
        tuple(bridge_start),
        tuple(bridge_control),
        frame_color,
        wall_px + 1,
        cv2.LINE_AA
    )

    cv2.line(
        overlay,
        tuple(bridge_control),
        tuple(bridge_end),
        frame_color,
        wall_px + 1,
        cv2.LINE_AA
    )

    # --------------------------------------------------------
    # Draw temple arms
    # --------------------------------------------------------

    left_lug = (
        left_pupil - horizontal_unit * (rim_width_px / 2.0)
    ).astype(int)

    right_lug = (
        right_pupil + horizontal_unit * (rim_width_px / 2.0)
    ).astype(int)

    cv2.line(
        overlay,
        tuple(left_lug),
        tuple(left_temple.astype(int)),
        frame_color,
        max(2, wall_px - 1),
        cv2.LINE_AA
    )

    cv2.line(
        overlay,
        tuple(right_lug),
        tuple(right_temple.astype(int)),
        frame_color,
        max(2, wall_px - 1),
        cv2.LINE_AA
    )

    # Final blend with original face image.
    final_render = cv2.addWeighted(
        overlay,
        0.88,
        image_rgb,
        0.12,
        0
    )

    # --------------------------------------------------------
    # Display before and after
    # --------------------------------------------------------

    if show_plot:
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(
            1, 2,
            figsize=(14, 7)
        )

        ax1.imshow(image_rgb)
        ax1.set_title(
            "Original Captured Face",
            fontweight="bold"
        )
        ax1.axis("off")

        ax2.imshow(final_render)
        ax2.set_title(
            "2D Eyewear Preview Overlay",
            fontweight="bold",
            color="#0284c7"
        )
        ax2.axis("off")

        plt.tight_layout()
        plt.show()

    # --------------------------------------------------------
    # Save output
    # --------------------------------------------------------

    final_bgr = cv2.cvtColor(
        final_render,
        cv2.COLOR_RGB2BGR
    )

    success = cv2.imwrite(
        str(output_path),
        final_bgr
    )

    if not success:
        raise IOError(f"Could not save output image: {output_path}")

    print("\n========================================")
    print("2D EYEWEAR FACE PREVIEW GENERATED")
    print("========================================")
    print(f"Output image: {output_path}")
    print(f"Eye-center distance: {eye_center_dist_px:.1f} pixels")
    print(f"Estimated head roll: {angle_deg:.2f} degrees")
    print("========================================")

    return str(output_path)


# ============================================================
# 3. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    try:
        headless = (
            os.environ.get("HEADLESS") == "1"
            or bool(os.environ.get("RENDER"))
            or (os.name != "nt" and not os.environ.get("DISPLAY"))
        )
        render_cad_frame_on_face(show_plot=not headless)

    except Exception as error:
        print(f"\nERROR: {error}")
