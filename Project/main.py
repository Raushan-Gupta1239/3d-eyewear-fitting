
import threading
import time
import webbrowser
from pathlib import Path

from web_app import app

# Server configuration
HOST = "127.0.0.1"
PORT = 5000

URL = f"http://{HOST}:{PORT}"


def open_dashboard():
    """Open the application in the default browser."""
    time.sleep(1.5)
    webbrowser.open_new_tab(URL)


def main():

    print("\n" + "=" * 55)
    print("          CUSTOM EYEWEAR STUDIO")
    print("=" * 55)

    print(f"Project directory: {Path(__file__).resolve().parent}")
    print(f"Dashboard URL: {URL}")

    print("\nStarting Flask server...")
    print("Opening browser automatically...")

    print("\nKeep this terminal running.")
    print("Press CTRL+C to stop the application.")

    print("=" * 55 + "\n")

    # Open browser in a separate thread
    browser_thread = threading.Thread(
        target=open_dashboard,
        daemon=True
    )
    browser_thread.start()

    try:
        app.run(
            host=HOST,
            port=PORT,
            debug=False,
            use_reloader=False,
            threaded=True
        )

    except KeyboardInterrupt:
        print("\nShutting down Custom Eyewear Studio...")

    finally:
        print("Application stopped.")


if __name__ == "__main__":
    main()
