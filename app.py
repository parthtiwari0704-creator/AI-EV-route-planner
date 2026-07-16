from flask import Flask, render_template, request
import joblib
import pandas as pd
from math import radians, sin, cos, sqrt, atan2
import os

app = Flask(__name__)

# Check if model exists
model_path = "models/ev_model.pkl"

if not os.path.exists(model_path):
    raise FileNotFoundError("Model not found! Run battery_model.py first.")

model = joblib.load(model_path)

locations = {
    "Pune": (18.5204, 73.8567),
    "Mumbai": (19.0760, 72.8777),
    "Nashik": (19.9975, 73.7898),
    "Nagpur": (21.1458, 79.0882),
    "Delhi": (28.6139, 77.2090),
    "Bangalore": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867)
}


def calculate_distance(lat1, lon1, lat2, lon2):
    R = 6371

    lat1 = radians(lat1)
    lon1 = radians(lon1)
    lat2 = radians(lat2)
    lon2 = radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return R * c


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    start = request.form["start"].strip().title()
    destination = request.form["destination"].strip().title()

    if start not in locations or destination not in locations:
        return render_template(
            "index.html",
            error="Invalid city name. Try Pune, Mumbai, Delhi, Bangalore, Hyderabad, Nashik or Nagpur."
        )

    battery = float(request.form["battery"])
    speed = float(request.form["speed"])
    temperature = float(request.form["temperature"])

    lat1, lon1 = locations[start]
    lat2, lon2 = locations[destination]

    distance = calculate_distance(lat1, lon1, lat2, lon2)

    input_df = pd.DataFrame({
        "distance": [distance],
        "speed": [speed],
        "temperature": [temperature],
        "battery_start": [battery]
    })

    battery_left = model.predict(input_df)[0]

    travel_time = distance / speed

    return render_template(
        "index.html",
        start=start,
        destination=destination,
        distance=round(distance, 2),
        battery_left=round(battery_left, 2),
        travel_time=round(travel_time, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)