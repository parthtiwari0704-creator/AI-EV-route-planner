import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/ev_model.pkl")

print("=" * 50)
print("AI EV Battery Prediction")
print("=" * 50)

distance = float(input("Enter Distance (km): "))
speed = float(input("Enter Speed (km/h): "))
temperature = float(input("Enter Temperature (°C): "))
battery = float(input("Enter Current Battery (%): "))

# Create input dataframe
input_data = pd.DataFrame({
    "distance": [distance],
    "speed": [speed],
    "temperature": [temperature],
    "battery_start": [battery]
})

# Predict
prediction = model.predict(input_data)

print("\nPredicted Remaining Battery:")
print(f"{prediction[0]:.2f}%")