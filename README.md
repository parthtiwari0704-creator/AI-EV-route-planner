# AI EV Route Planner

An intelligent Electric Vehicle (EV) routing system that optimizes travel paths by predicting energy consumption and locating optimal charging infrastructure.

## Repository Contents

* **`app.py`**: The main application entry point.
* **`route_planner.py`**: Core algorithm logic for calculating routes.
* **`battery_model.py`**: EV battery degradation and consumption logic.
* **`charging_station.py`**: Management and lookup of charging infrastructure.
* **`predict.py`**: Machine learning prediction scripts.
* **`requirements.txt`**: List of external Python dependencies.

## Getting Started

### Prerequisites
Make sure you have Python 3.9+ installed on your machine.

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com
   cd AI-EV-route-planner
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

To start the application, run the main file:
```bash
python app.py
```
## Dataset
The datasets used for training and route calculation are hosted on Kaggle due to file size constraints:
* Download the data files from the [Kaggle Dataset Link](https://kaggle.com).
* Place the downloaded `.csv` files inside a folder named `data/` in the project root directory before running `app.py`.
* * Download the data files from the [Kaggle Dataset Link](https://kaggle.com).

