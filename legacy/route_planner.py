from math import radians, sin, cos, sqrt, atan2

# Coordinates of some cities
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
    R = 6371  # Earth's radius in km

    lat1 = radians(lat1)
    lon1 = radians(lon1)
    lat2 = radians(lat2)
    lon2 = radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))

    return R * c

def get_route(start, destination):
    if start not in locations or destination not in locations:
        print("Invalid city name!")
        return

    lat1, lon1 = locations[start]
    lat2, lon2 = locations[destination]

    distance = calculate_distance(lat1, lon1, lat2, lon2)

    speed = 60  # km/h (average)

    travel_time = distance / speed

    print("=" * 50)
    print("AI EV Route Planner")
    print("=" * 50)
    print(f"Start City       : {start}")
    print(f"Destination City : {destination}")
    print(f"Distance         : {distance:.2f} km")
    print(f"Estimated Time   : {travel_time:.2f} hours")


if __name__ == "__main__":
    start = input("Enter Start City: ").strip().title()
destination = input("Enter Destination City: ").strip().title()

get_route(start, destination)