import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib
import os

# Load dataset
data = pd.read_csv("datasets/ev_data.csv")

# Features
X = data[["distance", "speed", "temperature", "battery_start"]]

# Target
y = data["battery_remaining"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

print("=" * 50)
print("EV Battery Prediction Model")
print("=" * 50)
print(f"Mean Absolute Error: {mae:.2f}")

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model
joblib.dump(model, "models/ev_model.pkl")

print("\n✅ Model trained successfully!")
print("Saved to: models/ev_model.pkl")