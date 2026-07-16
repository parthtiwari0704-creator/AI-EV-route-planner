import pandas as pd
from math import radians, sin, cos, sqrt, atan2

# Load charging station data
stations = pd.read_csv("datasets/charging_stations.csv")

# Function to calculate distance using Haversine formula
def calculate_distance(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km

    lat1 = radians(lat1)
    lon1 = radians(lon1)
    lat2 = radians(lat2)
    lon2 = radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return R * c

# Find nearest charging station
def find_nearest_station(user_lat, user_lon):

    nearest_station = None
    minimum_distance = float("inf")

    for _, row in stations.iterrows():

        distance = calculate_distance(
            user_lat,
            user_lon,
            row["Latitude"],
            row["Longitude"]
        )

        if distance < minimum_distance:
            minimum_distance = distance
            nearest_station = row

    print("=" * 50)
    print("Nearest Charging Station")
    print("=" * 50)
    print("Station :", nearest_station["Station"])
    print("Distance:", round(minimum_distance, 2), "km")


if __name__ == "__main__":

    print("Example Coordinates")
    print("Pune = 18.5204 , 73.8567")
    print("Mumbai = 19.0760 , 72.8777\n")

    lat = float(input("Enter Latitude : "))
    lon = float(input("Enter Longitude: "))

    find_nearest_station(lat, lon)