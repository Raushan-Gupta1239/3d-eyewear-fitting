
import os

from flask import (
    Blueprint, render_template, request, redirect,
    url_for, session, flash, current_app
)

from werkzeug.security import generate_password_hash, check_password_hash
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError
from authlib.integrations.flask_client import OAuth


# Authentication Blueprint
auth_bp = Blueprint("auth", __name__)

# MongoDB and OAuth references
users_collection = None
oauth = None


def init_auth(app):
    """Initialize MongoDB and Google OAuth using the main Flask app."""

    global users_collection, oauth

    mongo_uri = app.config.get("MONGO_URI")

    if not mongo_uri:
        raise ValueError("MONGO_URI is missing from .env")

    client = MongoClient(mongo_uri)

    try:
        db = client.get_default_database()
    except Exception:
        db = None

    if db is None:
        db = client["flask_db"]

    users_collection = db["users"]

    # Unique username index
    users_collection.create_index("username", unique=True)

    # Unique Google ID and email where present
    users_collection.create_index(
        "google_id",
        unique=True,
        partialFilterExpression={"google_id": {"$type": "string"}}
    )

    users_collection.create_index(
        "email",
        unique=True,
        partialFilterExpression={"email": {"$type": "string"}}
    )

    oauth = OAuth(app)

    oauth.register(
        name="google",
        client_id=app.config.get("GOOGLE_CLIENT_ID"),
        client_secret=app.config.get("GOOGLE_CLIENT_SECRET"),
        server_metadata_url=(
            "https://accounts.google.com/.well-known/openid-configuration"
        ),
        client_kwargs={"scope": "openid email profile"},
    )

    # Keep MongoDB client alive
    app.extensions["mongo_client"] = client


# -----------------------------
# Registration
# -----------------------------

@auth_bp.route("/register", methods=["GET", "POST"])
def register():

    if "user_id" in session:
        return redirect(url_for("index"))

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("All fields are required.", "error")
            return redirect(url_for("auth.register"))

        if len(password) < 8:
            flash("Password must contain at least 8 characters.", "error")
            return redirect(url_for("auth.register"))

        try:

            users_collection.insert_one({
                "username": username,
                "password": generate_password_hash(password),
                "auth_provider": "local"
            })

            flash("Registration successful! Please sign in.", "success")
            return redirect(url_for("auth.login"))

        except DuplicateKeyError:
            flash("Username already exists.", "error")

        except Exception:
            current_app.logger.exception("Registration error")
            flash("Registration failed. Please try again.", "error")

    return render_template("register.html")


# -----------------------------
# Login
# -----------------------------

@auth_bp.route("/login", methods=["GET", "POST"])
def login():

    if "user_id" in session:
        return redirect(url_for("index"))

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        try:

            user = users_collection.find_one({"username": username})

            if user and user.get("password") and check_password_hash(
                user["password"], password
            ):

                session.clear()

                session["user_id"] = str(user["_id"])
                session["username"] = user["username"]

                return redirect(url_for("index"))

            flash("Invalid username or password.", "error")

        except Exception:
            current_app.logger.exception("Login error")
            flash("Login failed. Please try again.", "error")

    return render_template("login.html")


# -----------------------------
# Google OAuth Login
# -----------------------------

@auth_bp.route("/login/google")
def google_login():

    google_id = current_app.config.get("GOOGLE_CLIENT_ID")
    google_secret = current_app.config.get("GOOGLE_CLIENT_SECRET")

    if not google_id or not google_secret:
        flash("Google login is not configured.", "error")
        return redirect(url_for("auth.login"))

    redirect_uri = url_for(
        "auth.google_callback",
        _external=True
    )

    return oauth.google.authorize_redirect(redirect_uri)


# -----------------------------
# Google OAuth Callback
# -----------------------------

@auth_bp.route("/login/google/callback")
def google_callback():

    try:

        token = oauth.google.authorize_access_token()

        user_info = token.get("userinfo")

        if not user_info:
            response = oauth.google.get(
                "https://openidconnect.googleapis.com/v1/userinfo",
                token=token
            )
            user_info = response.json()

        email = user_info.get("email")
        google_id = user_info.get("sub")

        if (
            not email
            or not google_id
            or not user_info.get("email_verified")
        ):
            flash("Google account email could not be verified.", "error")
            return redirect(url_for("auth.login"))

        # Find only by verified Google identity first.
        user = users_collection.find_one({"google_id": google_id})

        if not user:

            # Do not silently link a local account based only on matching email.
            existing = users_collection.find_one({"email": email})

            if existing:
                flash(
                    "An account with this email already exists. "
                    "Please sign in using its original method.",
                    "error"
                )
                return redirect(url_for("auth.login"))

            username = email

            result = users_collection.insert_one({
                "username": username,
                "email": email,
                "name": user_info.get("name", ""),
                "google_id": google_id,
                "auth_provider": "google"
            })

            user_id = str(result.inserted_id)

        else:
            user_id = str(user["_id"])
            username = user["username"]

        session.clear()
        session["user_id"] = user_id
        session["username"] = username

        return redirect(url_for("index"))

    except Exception:
        current_app.logger.exception("Google OAuth error")
        flash("Google login failed. Please try again.", "error")
        return redirect(url_for("auth.login"))


# -----------------------------
# Logout
# -----------------------------

@auth_bp.route("/logout", methods=["POST"])
def logout():

    session.clear()

    flash("You have been logged out.", "success")

    return redirect(url_for("auth.login"))
