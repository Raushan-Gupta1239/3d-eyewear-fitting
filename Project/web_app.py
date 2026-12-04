
from pathlib import Path
import json
import os
import subprocess
import sys
import threading

from dotenv import load_dotenv
from flask import (
    Flask,
    jsonify,
    render_template,
    send_from_directory,
    redirect,
    url_for,
    session
)
from functools import wraps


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

def run_script(stage_key):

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
        # CAMERA CAPTURE
        # ---------------------------------------------

        if stage_key == "capture":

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

        # ---------------------------------------------
        # OTHER PIPELINE SCRIPTS
        # ---------------------------------------------

        else:

            completed = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(BASE_DIR),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=600
            )

            log = (
                completed.stdout or ""
            ) + (
                "\n" + completed.stderr
                if completed.stderr else ""
            )

            if completed.returncode != 0:

                return {
                    "success": False,
                    "message": "Script execution failed.",
                    "log": log
                }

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

        return {
            "success": True,
            "message": "Stage completed successfully.",
            "log": log,
            "outputs": config["outputs"]
        }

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

    return render_template("index.html")


# =====================================================
# 10. GET PIPELINE STATE
# =====================================================

@app.get("/api/state")
@api_login_required
def get_state():

    with state_lock:
        return jsonify(state)


# =====================================================
# 11. RUN INDIVIDUAL PIPELINE STAGE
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

    result = run_script(stage_key)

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
        200 if result["success"] else 500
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

    for key in order:

        result = run_script(key)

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
                "url": f"/files/{filename}"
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

    return jsonify(data)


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
