import os
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache, wraps
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from werkzeug.security import check_password_hash, generate_password_hash

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

try:
    from pymongo import MongoClient
    from pymongo.errors import PyMongoError
except ImportError:
    MongoClient = None

    class PyMongoError(Exception):
        pass


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Agmar.csv"
MODEL_PATH = BASE_DIR / "model.h5"
PHONE_PATTERN = re.compile(r"^\+[1-9]\d{9,14}$")

load_dotenv(BASE_DIR / ".env")
DUMMY_RESET_OTP = os.getenv("DUMMY_RESET_OTP", "123456")

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "change-this-local-secret")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


def get_users_collection():
    if MongoClient is None:
        raise RuntimeError("Install pymongo with: pip install -r requirements.txt")

    mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
    db_name = os.getenv("MONGO_DB_NAME", "arecanut_price_app")
    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=4000)
    client.admin.command("ping")
    db = client[db_name]
    users = db["users"]
    users.create_index("email", unique=True)
    users.create_index("phone", unique=True)
    return users


def json_error(message, status=400):
    return jsonify({"ok": False, "message": message}), status


def normalize_email(email):
    return str(email or "").strip().lower()


def normalize_phone(phone):
    return str(phone or "").strip().replace(" ", "")


def validate_phone(phone):
    return bool(PHONE_PATTERN.fullmatch(phone))


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            if request.path.startswith("/api/"):
                return json_error("Please log in first.", 401)
            return redirect(url_for("login_page"))
        return view(*args, **kwargs)

    return wrapped


def get_dummy_otp():
    return DUMMY_RESET_OTP if DUMMY_RESET_OTP.isdigit() and len(DUMMY_RESET_OTP) == 6 else "123456"


def public_user(user):
    return {
        "name": user.get("name", ""),
        "email": user.get("email", ""),
        "phone": user.get("phone", ""),
    }


@lru_cache(maxsize=1)
def load_dataset():
    df = pd.read_csv(DATA_PATH)
    df["Price Date"] = pd.to_datetime(df["Price Date"], format="%d-%b-%y")
    df["Year"] = df["Price Date"].dt.year
    df["Month"] = df["Price Date"].dt.month
    df = df.sort_values("Price Date").reset_index(drop=True)
    return df


@lru_cache(maxsize=1)
def load_artifacts():
    from tensorflow.keras.models import load_model

    df = load_dataset()
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    x_scaler.fit(df[["Year", "Month"]])
    y_scaler.fit(df[["Modal Price (Rs./Quintal)"]])
    model = load_model(MODEL_PATH, compile=False)
    return model, x_scaler, y_scaler


def predict_price(year, month):
    model, x_scaler, y_scaler = load_artifacts()
    features = pd.DataFrame([[year, month]], columns=["Year", "Month"])
    scaled = x_scaler.transform(features)
    scaled = np.reshape(scaled, (scaled.shape[0], 1, scaled.shape[1]))
    prediction = model.predict(scaled, verbose=0)
    return float(y_scaler.inverse_transform(prediction)[0][0])


def month_name(month):
    return pd.Timestamp(year=2024, month=month, day=1).strftime("%b")


@app.route("/")
@app.route("/index.html")
@login_required
def index():
    return render_template("home.html")


@app.get("/login")
def login_page():
    return render_template("auth.html", initial_mode="login")


@app.get("/register")
def register_page():
    return render_template("auth.html", initial_mode="register")


@app.get("/forgot-password")
def forgot_password_page():
    return render_template("auth.html", initial_mode="forgot")


@app.post("/api/auth/register")
def register_user():
    payload = request.get_json(force=True)
    name = str(payload.get("name", "")).strip()
    email = normalize_email(payload.get("email"))
    phone = normalize_phone(payload.get("phone"))
    password = str(payload.get("password", ""))

    if len(name) < 2:
        return json_error("Enter your full name.")
    if "@" not in email or "." not in email:
        return json_error("Enter a valid email address.")
    if not validate_phone(phone):
        return json_error("Enter a valid phone number in E.164 format, for example +919876543210.")
    if len(password) < 8:
        return json_error("Password must be at least 8 characters.")

    try:
        users = get_users_collection()
        existing_user = users.find_one({"$or": [{"email": email}, {"phone": phone}]})
        if existing_user:
            return json_error("An account already exists with this email or phone number.", 409)

        result = users.insert_one(
            {
                "name": name,
                "email": email,
                "phone": phone,
                "password_hash": generate_password_hash(password),
                "created_at": datetime.now(timezone.utc),
                "reset_otp_hash": None,
                "reset_otp_expires_at": None,
            }
        )
        session["user_id"] = str(result.inserted_id)
        session["user_email"] = email
        return jsonify({"ok": True, "message": "Registration complete.", "redirect": url_for("index")})
    except (PyMongoError, RuntimeError) as error:
        return json_error(str(error) or "Could not connect to MongoDB. Check your database settings.", 503)


@app.post("/api/auth/login")
def login_user():
    payload = request.get_json(force=True)
    email = normalize_email(payload.get("email"))
    password = str(payload.get("password", ""))

    try:
        users = get_users_collection()
        user = users.find_one({"email": email})
        if not user or not check_password_hash(user.get("password_hash", ""), password):
            return json_error("Email or password is incorrect.", 401)

        session["user_id"] = str(user["_id"])
        session["user_email"] = user["email"]
        return jsonify({"ok": True, "message": "Login successful.", "redirect": url_for("index")})
    except (PyMongoError, RuntimeError) as error:
        return json_error(str(error) or "Could not connect to MongoDB. Check your database settings.", 503)


@app.post("/api/auth/request-otp")
def request_password_otp():
    payload = request.get_json(force=True)
    phone = normalize_phone(payload.get("phone"))
    if not validate_phone(phone):
        return json_error("Enter your registered phone number in E.164 format, for example +919876543210.")

    try:
        users = get_users_collection()
        user = users.find_one({"phone": phone})
        if not user:
            return json_error("No account is registered with that phone number.", 404)

        otp = get_dummy_otp()
        users.update_one(
            {"_id": user["_id"]},
            {
                "$set": {
                    "reset_otp_hash": generate_password_hash(otp),
                    "reset_otp_expires_at": datetime.now(timezone.utc) + timedelta(minutes=10),
                }
            },
        )
        return jsonify({"ok": True, "message": f"Dummy OTP ready. Use {otp} to reset your password."})
    except (PyMongoError, RuntimeError) as error:
        return json_error(str(error) or "Could not connect to MongoDB. Check your database settings.", 503)


@app.post("/api/auth/reset-password")
def reset_password():
    payload = request.get_json(force=True)
    phone = normalize_phone(payload.get("phone"))
    otp = str(payload.get("otp", "")).strip()
    new_password = str(payload.get("password", ""))

    if not validate_phone(phone):
        return json_error("Enter your registered phone number in E.164 format.")
    if len(otp) != 6 or not otp.isdigit():
        return json_error("Enter the 6-digit OTP.")
    if len(new_password) < 8:
        return json_error("New password must be at least 8 characters.")

    try:
        users = get_users_collection()
        user = users.find_one({"phone": phone})
        if not user or not user.get("reset_otp_hash"):
            return json_error("Request a fresh OTP first.", 400)

        expires_at = user.get("reset_otp_expires_at")
        if expires_at and expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if not expires_at or expires_at < datetime.now(timezone.utc):
            return json_error("That OTP has expired. Request a new one.", 400)
        if not check_password_hash(user["reset_otp_hash"], otp):
            return json_error("The OTP is incorrect.", 401)

        users.update_one(
            {"_id": user["_id"]},
            {
                "$set": {"password_hash": generate_password_hash(new_password)},
                "$unset": {"reset_otp_hash": "", "reset_otp_expires_at": ""},
            },
        )
        return jsonify({"ok": True, "message": "Password updated. You can log in now."})
    except (PyMongoError, RuntimeError) as error:
        return json_error(str(error) or "Could not connect to MongoDB. Check your database settings.", 503)


@app.post("/api/auth/logout")
def logout_user():
    session.clear()
    return jsonify({"ok": True, "redirect": url_for("login_page")})


@app.get("/api/auth/me")
def current_user():
    email = session.get("user_email")
    if not email:
        return jsonify({"ok": True, "user": None})

    try:
        user = get_users_collection().find_one({"email": email})
        return jsonify({"ok": True, "user": public_user(user) if user else None})
    except (PyMongoError, RuntimeError) as error:
        return json_error(str(error) or "Could not connect to MongoDB. Check your database settings.", 503)


@app.get("/api/overview")
@login_required
def overview():
    df = load_dataset()
    latest = df.iloc[-1]
    monthly = (
        df.groupby(["Year", "Month"], as_index=False)["Modal Price (Rs./Quintal)"]
        .mean()
        .tail(18)
    )
    trend = []
    for _, row in monthly.iterrows():
        trend.append(
            {
                "label": f"{month_name(int(row['Month']))} {int(row['Year'])}",
                "price": round(float(row["Modal Price (Rs./Quintal)"]), 2),
            }
        )

    return jsonify(
        {
            "records": int(len(df)),
            "yearStart": int(df["Year"].min()),
            "yearEnd": int(df["Year"].max()),
            "latestDate": latest["Price Date"].strftime("%d %b %Y"),
            "latestPrice": float(latest["Modal Price (Rs./Quintal)"]),
            "averagePrice": round(float(df["Modal Price (Rs./Quintal)"].mean()), 2),
            "lowestPrice": float(df["Modal Price (Rs./Quintal)"].min()),
            "highestPrice": float(df["Modal Price (Rs./Quintal)"].max()),
            "trend": trend,
        }
    )


@app.post("/api/predict")
@login_required
def predict():
    payload = request.get_json(force=True)
    year = int(payload.get("year", 2024))
    month = int(payload.get("month", 1))
    if month < 1 or month > 12:
        return jsonify({"error": "Month must be between 1 and 12."}), 400

    df = load_dataset()
    predicted = predict_price(year, month)
    matching_month = df[(df["Year"] == year) & (df["Month"] == month)]
    historical_average = None
    if not matching_month.empty:
        historical_average = round(
            float(matching_month["Modal Price (Rs./Quintal)"].mean()), 2
        )

    previous_month = month - 1 if month > 1 else 12
    previous_year = year if month > 1 else year - 1
    previous_prediction = predict_price(previous_year, previous_month)
    direction = "steady"
    if predicted > previous_prediction * 1.02:
        direction = "rising"
    elif predicted < previous_prediction * 0.98:
        direction = "cooling"

    return jsonify(
        {
            "year": year,
            "month": month,
            "monthLabel": month_name(month),
            "predictedPrice": round(predicted, 2),
            "previousPrediction": round(previous_prediction, 2),
            "direction": direction,
            "historicalAverage": historical_average,
        }
    )


@app.get("/api/evaluate")
@login_required
def evaluate():
    df = load_dataset()
    model, x_scaler, y_scaler = load_artifacts()
    x_scaled = x_scaler.transform(df[["Year", "Month"]])
    y_scaled = y_scaler.transform(df[["Modal Price (Rs./Quintal)"]])
    _, x_test, _, y_test = train_test_split(
        x_scaled, y_scaled, test_size=0.2, random_state=42
    )
    x_test = np.reshape(x_test, (x_test.shape[0], 1, x_test.shape[1]))
    predictions = model.predict(x_test, verbose=0)
    mse = float(mean_squared_error(y_test, predictions))
    actual_prices = y_scaler.inverse_transform(y_test)
    predicted_prices = y_scaler.inverse_transform(predictions)

    samples = []
    for index in range(min(5, len(predicted_prices))):
        samples.append(
            {
                "actual": round(float(actual_prices[index][0]), 2),
                "predicted": round(float(predicted_prices[index][0]), 2),
                "gap": round(float(predicted_prices[index][0] - actual_prices[index][0]), 2),
            }
        )

    return jsonify({"mse": mse, "samples": samples})


if __name__ == "__main__":
    app.run(debug=True)
