# Arecanut Price Prediction

This project is a Flask web application for predicting arecanut modal prices using an LSTM model trained on the `Agmar.csv` dataset. It includes a login/register system backed by MongoDB, a dummy OTP password reset flow, and a dashboard for running month/year price predictions.

## Tech Stack

- Python 3.10 or newer
- Flask for the web backend
- MongoDB for storing registered users
- PyMongo for MongoDB access
- TensorFlow/Keras for loading the saved LSTM model
- pandas and NumPy for dataset processing
- scikit-learn for scaling and model evaluation
- HTML, CSS, and JavaScript for the frontend
- python-dotenv for environment variables

## Project Files

- `app.py` - main Flask application, auth routes, prediction APIs
- `Agmar.csv` - historical arecanut market dataset
- `model.h5` - saved LSTM model
- `templates/home.html` - prediction dashboard page
- `templates/auth.html` - login, register, and forgot password page
- `requirements.txt` - Python packages to install
- `.env.example` - sample environment configuration

## Requirements To Install

Install these before running the project:

1. Python 3.10+
2. MongoDB Community Server or MongoDB Atlas account
3. Python packages from `requirements.txt`

Python packages used by the app:

```text
pandas
numpy
scikit-learn
tensorflow
flask
python-dotenv
pymongo
```

## How To Run The Project

### 1. Open The Project Folder

```powershell
cd F:\ArecanutPricePrediction-main\Arecnut
```

### 2. Create A Virtual Environment

```powershell
python -m venv venv
```

Activate it:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

If TensorFlow installation fails, update pip first:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start MongoDB

If you use local MongoDB, start MongoDB before running Flask:

```powershell
mongod
```

Default local connection:

```text
mongodb://localhost:27017/
```

For MongoDB Atlas, create a cluster, add a database user, allow your IP address, and copy the Atlas connection string.

### 5. Create The `.env` File

Copy `.env.example` and rename the copy to `.env`.

Example `.env`:

```env
SECRET_KEY=replace-with-a-long-random-secret
MONGO_URI=mongodb://localhost:27017/
MONGO_DB_NAME=arecanut_price_app
DUMMY_RESET_OTP=123456
```

For MongoDB Atlas, replace `MONGO_URI` with your Atlas URI:

```env
MONGO_URI=mongodb+srv://username:password@cluster-name.mongodb.net/
```

### 6. Run The Flask App

```powershell
python app.py
```

The app will start at:

```text
http://127.0.0.1:5000
```

### 7. Open Login Page

Open this URL in your browser:

```text
http://127.0.0.1:5000/login
```

First register a user, then log in to access the prediction dashboard.

## Authentication Pages

- `/login` - login page
- `/register` - register page
- `/forgot-password` - reset password page

## Auth API Routes

- `POST /api/auth/register` - creates a user in MongoDB
- `POST /api/auth/login` - logs in a registered user
- `POST /api/auth/request-otp` - creates a dummy OTP for password reset
- `POST /api/auth/reset-password` - resets password using the dummy OTP
- `POST /api/auth/logout` - logs out the current user
- `GET /api/auth/me` - returns the logged-in user

## Dummy OTP Flow

The forgot password feature uses a dummy OTP instead of sending SMS.

Default OTP:

```text
123456
```

You can change it in `.env`:

```env
DUMMY_RESET_OTP=654321
```

Forgot password steps:

1. Go to `/forgot-password`
2. Enter the registered phone number
3. The page displays the dummy OTP
4. Enter the OTP and a new password
5. Log in with the new password

## Prediction API Routes

- `GET /api/overview` - returns dataset summary and recent monthly trend
- `POST /api/predict` - predicts price for selected year and month
- `GET /api/evaluate` - returns saved model evaluation samples

## Common Issues

### Login page opens, but register/login shows MongoDB error

Make sure MongoDB is running and `MONGO_URI` is correct in `.env`.

### `ModuleNotFoundError: No module named 'pymongo'`

Run:

```powershell
pip install -r requirements.txt
```

### TensorFlow install error

Use a supported Python version such as Python 3.10 or 3.11, then reinstall:

```powershell
pip install tensorflow
```

### Dashboard redirects to login

This is expected. Register and log in first because the dashboard is protected.

## Notes

- User passwords are stored as hashed values.
- Dummy OTP is for development/demo use only.
- Use a real SMS provider before using OTP reset in production.
- Keep `.env` private and do not upload it to GitHub.
