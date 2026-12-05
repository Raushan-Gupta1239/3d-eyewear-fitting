
from pathlib import Path
import base64
import contextlib
import io
import json
import os
import subprocess
import sys
import threading

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLBACKEND", "Agg")

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_from_directory,
    redirect,
    url_for,
    session
)
from functools import wraps
from werkzeug.middleware.proxy_fix import ProxyFix


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from backend/.env
load_dotenv(BASE_DIR / ".env")

# Enable insecure HTTP OAuth only for local development.
# Remove this setting when deploying with HTTPS.
if os.getenv("AUTHLIB_INSECURE_TRANSPORT") == "1":
    os.environ["AUTHLIB_INSECURE_TRANSPORT"] = "1"


# =====================================================
# 2. FLASK APPLICATION
# =====================================================

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static")
)

# Trust Render / reverse-proxy headers so url_for(..., _external=True) uses https://
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

app.config["SECRET_KEY"] = os.environ["SECRET_KEY"]
app.config["MONGO_URI"] = os.environ["MONGO_URI"]

app.config["GOOGLE_CLIENT_ID"] = os.getenv("GOOGLE_CLIENT_ID")
app.config["GOOGLE_CLIENT_SECRET"] = os.getenv("GOOGLE_CLIENT_SECRET")

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SECURE=(
        os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"
    ),
    SESSION_COOKIE_SAMESITE="Lax"
)


# =====================================================
# 3. AUTHENTICATION BLUEPRINT
# =====================================================

from auth import auth_bp, init_auth

# Initialize MongoDB and Google OAuth
init_auth(app)

# Register authentication routes
app.register_blueprint(auth_bp)


# =====================================================
# 4. AUTHENTICATION DECORATORS
# =====================================================

def login_required(f):
    """Protect browser pages from unauthenticated access."""

    @wraps(f)
    def decorated_function(*args, **kwargs):

        if "user_id" not in session:
            return redirect(url_for("auth.login"))

        return f(*args, **kwargs)

    return decorated_function


def api_login_required(f):
    """Protect API endpoints from unauthenticated requests."""

    @wraps(f)
    def decorated_function(*args, **kwargs):

        if "user_id" not in session:
            return jsonify({
                "success": False,
                "message": "Authentication required. Please log in."
            }), 401

        return f(*args, **kwargs)

    return decorated_function


# =====================================================
# 5. EYEWEAR PIPELINE CONFIGURATION
# =====================================================

STAGES = {

    "capture": {
        "label": "Capture face & calculate measurements",
        "script": "camera.py",
        "outputs": [
            "face_capture.jpg",
            "measurements.json"
        ],
    },

    "cad": {
        "label": "Generate custom 3D eyewear",
        "script": "eyewear.py",
        "outputs": [
            "custom_eyewear_frame.stl"
        ],
    },

    "fit": {
        "label": "Run fit simulation",
        "script": "fit_simulator.py",
        "outputs": [
            "ergonomic_report.json"
        ],
    },

    "overlay": {
        "label": "Generate face overlay preview",
        "script": "face_overlay.py",
        "outputs": [
            "custom_fitted_face.jpg"
        ],
    },
}


OUTPUT_FILES = {
    "face_capture.jpg",
    "measurements.json",
    "custom_eyewear_frame.stl",
    "ergonomic_report.json",
    "custom_fitted_face.jpg",
}


# =====================================================
# 6. PIPELINE STATE
# =====================================================

state_lock = threading.Lock()

state = {
    "running": False,
    "stage": None,
    "status": "idle",
    "message": "Ready",
    "log": "",
}


# =====================================================
# 7. RUN INDIVIDUAL PIPELINE SCRIPTS
# =====================================================

def _is_headless_env():
    """Return True when running on a cloud/headless server without a desktop display."""
    if os.environ.get("HEADLESS") == "1" or os.environ.get("RENDER"):
        return True
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        return True
    return False


def _clear_files(*filenames):
    """Delete generated pipeline artifacts when upstream inputs change."""
    for name in filenames:
        path = BASE_DIR / name
        if path.exists():
            path.unlink()


def _run_stage_in_process(stage_key, use_existing_capture=False, norm_landmarks=None):
    """Execute a pipeline stage inside the current Python process for fast, low-memory cloud execution."""
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if stage_key == "capture":
            import camera

            capture_img_path = BASE_DIR / "face_capture.jpg"
            metrics_path = BASE_DIR / "measurements.json"
            landmarks_path = BASE_DIR / "face_landmarks.json"

            if not capture_img_path.is_file():
                return {
                    "success": False,
                    "message": "No face image captured yet. Use the browser webcam or upload a photo in Stage 01 first.",
                    "log": "Server-side OpenCV webcam is unavailable in cloud/headless mode. Capture or upload a photo from your browser.",
                }

            if (
                norm_landmarks is None
                and use_existing_capture
                and metrics_path.is_file()
                and landmarks_path.is_file()
            ):
                return {
                    "success": True,
                    "message": "Using existing captured photo and extracted measurements.",
                    "log": "Reused existing face_capture.jpg, measurements.json, and face_landmarks.json.",
                }

            try:
                measurements, _ = camera.run_capture(
                    capture_img_path,
                    headless=True,
                    norm_landmarks=norm_landmarks,
                )
            except OSError as os_err:
                return {
                    "success": False,
                    "message": "Server MediaPipe runtime could not load OpenGL libraries. Capture or upload a frontal photo from the browser so landmarks are extracted client-side.",
                    "log": f"{buf.getvalue()}\n{os_err!r}",
                }

            if not measurements:
                return {
                    "success": False,
                    "message": "No face detected in photo. Look straight at the camera with better lighting.",
                    "log": buf.getvalue(),
                }

        elif stage_key == "cad":
            if not (BASE_DIR / "measurements.json").is_file():
                return {
                    "success": False,
                    "status_code": 400,
                    "message": "Facial measurements missing. Complete Stage 01 (Face capture) first.",
                    "log": "Stage 02 requires measurements.json generated by Stage 01.",
                }
            _clear_files("custom_eyewear_frame.stl", "ergonomic_report.json")
            import eyewear

            eyewear.main()

        elif stage_key == "fit":
            if not (BASE_DIR / "measurements.json").is_file():
                return {
                    "success": False,
                    "status_code": 400,
                    "message": "Facial measurements missing. Complete Stage 01 (Face capture) first.",
                    "log": "Stage 03 requires measurements.json from Stage 01.",
                }
            if not (BASE_DIR / "custom_eyewear_frame.stl").is_file():
                return {
                    "success": False,
                    "status_code": 400,
                    "message": "3D eyewear STL missing. Complete Stage 02 (Generate 3D eyewear) first.",
                    "log": "Stage 03 requires custom_eyewear_frame.stl from Stage 02.",
                }
            _clear_files("ergonomic_report.json")
            from fit_simulator import BiomechanicalFitSimulator

            simulator = BiomechanicalFitSimulator()
            fit_results = simulator.simulate_contact_mechanics()
            simulator.export_report(fit_results)

        elif stage_key == "overlay":
            if not (BASE_DIR / "face_capture.jpg").is_file():
                return {
                    "success": False,
                    "status_code": 400,
                    "message": "Captured face image missing. Complete Stage 01 (Face capture) first.",
                    "log": "Stage 04 requires face_capture.jpg from Stage 01.",
                }
            _clear_files("custom_fitted_face.jpg")
            import face_overlay

            face_overlay.render_cad_frame_on_face(show_plot=False)

    return {
        "success": True,
        "message": "Stage completed successfully.",
        "log": buf.getvalue(),
    }


def run_script(stage_key, use_existing_capture=False, norm_landmarks=None):

    config = STAGES[stage_key]

    script_path = BASE_DIR / config["script"]

    process = None

    if not script_path.exists():

        return {
            "success": False,
            "message": f"Script not found: {config['script']}",
            "log": ""
        }

    print(f"\nStarting {config['script']}...")

    try:

        # ---------------------------------------------
        # CAMERA CAPTURE (desktop webcam vs in-process)
        # ---------------------------------------------

        if stage_key == "capture" and not (use_existing_capture or _is_headless_env()):

            _clear_files(
                "face_landmarks.json",
                "measurements.json",
                "custom_eyewear_frame.stl",
                "ergonomic_report.json",
                "custom_fitted_face.jpg",
            )

            process = subprocess.Popen(
                [sys.executable, str(script_path)],
                cwd=str(BASE_DIR),
                stdout=None,
                stderr=None,
                stdin=None
            )

            print("Camera process started.")
            print("Waiting for image capture...")

            return_code = process.wait(timeout=600)

            if return_code != 0:

                return {
                    "success": False,
                    "message": (
                        f"Camera script failed: exit code {return_code}"
                    ),
                    "log": (
                        "Check the VS Code terminal for the Python error."
                    )
                }

            log = "Camera capture completed."

        else:

            in_proc = _run_stage_in_process(
                stage_key,
                use_existing_capture=use_existing_capture,
                norm_landmarks=norm_landmarks,
            )
            if not in_proc["success"]:
                return in_proc
            log = in_proc["log"]

        # ---------------------------------------------
        # VERIFY OUTPUT FILES
        # ---------------------------------------------

        missing = [
            name
            for name in config["outputs"]
            if not (BASE_DIR / name).is_file()
        ]

        if missing:

            return {
                "success": False,
                "message": "Expected output files missing.",
                "log": ", ".join(missing)
            }

        payload = {
            "success": True,
            "message": "Stage completed successfully.",
            "log": log,
            "outputs": config["outputs"]
        }
        if stage_key == "capture" and (BASE_DIR / "measurements.json").is_file():
            try:
                payload["measurements"] = json.loads(
                    (BASE_DIR / "measurements.json").read_text(encoding="utf-8")
                )
            except Exception:
                pass
        return payload

    except subprocess.TimeoutExpired as error:

        if process is not None and process.poll() is None:
            process.kill()
            process.wait()

        return {
            "success": False,
            "message": "Pipeline execution timed out.",
            "log": str(error)
        }

    except Exception as error:

        return {
            "success": False,
            "message": str(error),
            "log": repr(error)
        }


# =====================================================
# 8. HOME ROUTE
# =====================================================

@app.get("/")
def home():

    if "user_id" in session:
        return redirect(url_for("index"))

    return redirect(url_for("auth.register"))


# =====================================================
# 9. EYEWEAR DASHBOARD
# =====================================================

@app.get("/index")
@login_required
def index():

    return render_template(
        "index.html",
        username=session.get("username", "Studio User")
    )


# =====================================================
# 10. GET PIPELINE STATE
# =====================================================

@app.get("/api/state")
@api_login_required
def get_state():

    with state_lock:
        return jsonify(state)


# =====================================================
# 11. UPLOAD / BROWSER CAMERA CAPTURE
# =====================================================

@app.post("/api/upload-capture")
@api_login_required
def upload_capture():

    with state_lock:
        if state["running"]:
            return jsonify({
                "success": False,
                "message": "Another stage is already running. Wait for it to finish."
            }), 409

        state.update({
            "running": True,
            "stage": "capture",
            "status": "running",
            "message": "Processing captured face photo...",
            "log": "",
        })

    try:
        image_bytes = None
        landmarks = None
        if "image" in request.files and request.files["image"].filename:
            image_bytes = request.files["image"].read()
            raw_landmarks = request.form.get("landmarks")
            if raw_landmarks:
                try:
                    landmarks = json.loads(raw_landmarks)
                except Exception:
                    landmarks = None
        else:
            payload = request.get_json(silent=True) or {}
            data_url = payload.get("image_data_url", "")
            landmarks = payload.get("landmarks")
            if "," in data_url:
                _, encoded = data_url.split(",", 1)
                image_bytes = base64.b64decode(encoded)

        if not image_bytes:
            with state_lock:
                state.update({"running": False, "status": "error", "message": "No image provided."})
            return jsonify({"success": False, "message": "No image provided."}), 400

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            with state_lock:
                state.update({"running": False, "status": "error", "message": "Invalid image file."})
            return jsonify({"success": False, "message": "Could not decode image."}), 400

        _clear_files(
            "face_landmarks.json",
            "measurements.json",
            "custom_eyewear_frame.stl",
            "ergonomic_report.json",
            "custom_fitted_face.jpg",
        )

        capture_path = BASE_DIR / "face_capture.jpg"
        cv2.imwrite(str(capture_path), img_bgr)

        result = run_script("capture", use_existing_capture=True, norm_landmarks=landmarks)
        if not result.get("success") and capture_path.exists():
            capture_path.unlink()

    except Exception as error:
        result = {
            "success": False,
            "message": f"Capture upload failed: {error}",
            "log": repr(error),
        }

    with state_lock:
        state.update({
            "running": False,
            "stage": "capture",
            "status": "success" if result["success"] else "error",
            "message": result["message"],
            "log": result.get("log", ""),
        })

    return jsonify(result), (200 if result["success"] else 422)


# =====================================================
# 11B. RUN INDIVIDUAL PIPELINE STAGE
# =====================================================

@app.post("/api/run/<stage_key>")
@api_login_required
def run_stage(stage_key):

    if stage_key not in STAGES:

        return jsonify({
            "success": False,
            "message": "Unknown stage"
        }), 404

    with state_lock:

        if state["running"]:

            return jsonify({
                "success": False,
                "message": (
                    "Another stage is already running. "
                    "Wait for it to finish."
                )
            }), 409

        state.update({
            "running": True,
            "stage": stage_key,
            "status": "running",
            "message": (
                f"Running {STAGES[stage_key]['label']}..."
            ),
            "log": "",
        })

    payload = request.get_json(silent=True) or {}
    use_existing = bool(payload.get("use_existing_capture"))
    result = run_script(stage_key, use_existing_capture=use_existing)

    with state_lock:

        state.update({
            "running": False,
            "stage": stage_key,
            "status": (
                "success" if result["success"] else "error"
            ),
            "message": result["message"],
            "log": result.get("log", ""),
        })

    return jsonify(result), (
        200 if result["success"] else result.get("status_code", 500)
    )


# =====================================================
# 12. RUN COMPLETE PIPELINE
# =====================================================

@app.post("/api/run-all")
@api_login_required
def run_all():

    with state_lock:

        if state["running"]:

            return jsonify({
                "success": False,
                "message": "Another stage is already running."
            }), 409

        state.update({
            "running": True,
            "stage": "all",
            "status": "running",
            "message": "Running complete pipeline...",
            "log": "",
        })

    combined_log = []

    order = [
        "capture",
        "cad",
        "fit",
        "overlay"
    ]

    payload = request.get_json(silent=True) or {}
    use_existing = bool(payload.get("use_existing_capture"))

    for key in order:

        with state_lock:
            state.update({
                "stage": key,
                "message": f"Running {STAGES[key]['label']}...",
            })

        result = run_script(key, use_existing_capture=use_existing)

        combined_log.append(
            f"\n{'=' * 18} "
            f"{STAGES[key]['label']} "
            f"{'=' * 18}\n"
            + result.get("log", "")
        )

        if not result["success"]:

            final = {
                "success": False,
                "message": (
                    f"Pipeline stopped at: "
                    f"{STAGES[key]['label']}. "
                    f"{result['message']}"
                ),
                "log": "\n".join(combined_log)[-16000:],
            }

            break

    else:

        final = {
            "success": True,
            "message": "All pipeline stages completed.",
            "log": "\n".join(combined_log)[-16000:],
        }

    with state_lock:

        state.update({
            "running": False,
            "stage": "all",
            "status": (
                "success" if final["success"] else "error"
            ),
            "message": final["message"],
            "log": final["log"],
        })

    return jsonify(final), (
        200 if final["success"] else 500
    )


# =====================================================
# 13. FETCH GENERATED RESULTS
# =====================================================

@app.get("/api/results")
@api_login_required
def results():

    data = {}

    for filename in OUTPUT_FILES:

        path = BASE_DIR / filename

        if path.is_file():

            item = {
                "exists": True,
                "url": f"/files/{filename}",
                "mtime": round(path.stat().st_mtime, 6)
            }

            if filename.endswith(".json"):

                try:

                    item["data"] = json.loads(
                        path.read_text(encoding="utf-8")
                    )

                except Exception as error:

                    item["error"] = str(error)

            data[filename] = item

        else:

            data[filename] = {
                "exists": False
            }

    data["_meta"] = {
        "has_landmarks": (BASE_DIR / "face_landmarks.json").is_file()
    }
    return jsonify(data)


@app.get("/api/face-landmarks")
@api_login_required
def get_face_landmarks():
    """Return cached 478 normalized face landmarks and capture image metadata for the 3D face viewer."""
    capture_path = BASE_DIR / "face_capture.jpg"
    landmarks_path = BASE_DIR / "face_landmarks.json"

    if not capture_path.is_file():
        return jsonify({
            "image_exists": False,
            "landmarks": None,
            "aspect_ratio": 1.333,
            "mtime": None,
        })

    aspect_ratio = 1.333
    img_bgr = cv2.imread(str(capture_path))
    if img_bgr is not None:
        h, w = img_bgr.shape[:2]
        if h > 0:
            aspect_ratio = round(w / h, 6)

    landmarks = None
    if landmarks_path.is_file():
        try:
            loaded = json.loads(landmarks_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list) and len(loaded) >= 478:
                landmarks = loaded[:478]
        except Exception:
            landmarks = None

    return jsonify({
        "image_exists": True,
        "landmarks": landmarks,
        "aspect_ratio": aspect_ratio,
        "mtime": round(capture_path.stat().st_mtime, 6),
    })


# =====================================================
# 14. SERVE GENERATED FILES
# =====================================================

@app.get("/files/<path:filename>")
@login_required
def get_file(filename):

    if filename not in OUTPUT_FILES:
        return "Not found", 404

    return send_from_directory(
        BASE_DIR,
        filename
    )


@app.route("/face3d")
@login_required
def face3d():
    return render_template("face3d.html")


@app.get("/ar-preview")
@login_required
def ar_preview():
    return render_template("ar_preview.html")

# =====================================================
# 15. APPLICATION ENTRY POINT
# =====================================================

if __name__ == "__main__":

    print("Custom Eyewear Studio")
    print("Starting Flask application...")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
