Predictive Maintenance for Commercial Turbofan Engines



This an end-to-end machine learning system designed to predict the Remaining Useful Life (RUL) of turbofan engines using time-series sensor data. This project leverages a deep learning approach on the complex NASA C-MAPSS (FD004) dataset to build a robust prognostics model that can handle multiple operating conditions and fault modes. The final model is deployed as a production-ready, containerized API.

## 🚀 Key Features

* **Advanced Dataset**: Trained on the **C-MAPSS FD004** dataset, which includes data from **259** engines across **6 operating conditions** and **2 distinct fault modes**.
* **Physics-Informed ML**: Predicts a **Health Index (HI)** that decays exponentially from 1 (perfect health) to 0 (failure), more accurately modeling the physics of degradation than traditional linear RUL.
* **Deep Learning Model**: Utilizes an **LSTM (Long Short-Term Memory)** network built in **TensorFlow/Keras** to capture complex temporal dependencies in high-frequency sensor data.
* **Business-Aligned Evaluation**: Employs a **custom asymmetric loss function** from the PHM'08 Challenge, which penalizes high-risk (late) predictions more heavily, aligning model performance with real-world business costs.
* **Production-Ready Deployment**: The final model is containerized with **Docker** and served via a low-latency **REST API** using **FastAPI**, enabling real-time inference.

## 🛠️ Tech Stack

* **Data Processing**: Pandas, NumPy, Scikit-learn
* **Machine Learning**: TensorFlow 2.x, Keras
* **API & Deployment**: FastAPI, Uvicorn, Docker
* **Core Language**: Python 3.9+

## 📊 Project Workflow



1.  **Preprocessing (`1_preprocessing_advanced.py`)**:
    * Loads the raw FD004 dataset.
    * Normalizes sensor data *within* each of the 6 unique operating conditions to handle data drift.
    * Calculates the **Health Index (HI)** as the target variable for training.

2.  **Model Training (`2_train_lstm_advanced.py`)**:
    * One-hot encodes the operating conditions to be used as features.
    * Transforms the time-series data into sequences for the LSTM model.
    * Builds, compiles (with the custom loss function), and trains the LSTM network.
    * Saves the trained model, scaler, and feature columns for inference.

3.  **Deployment (`3_deployment_app_advanced.py`)**:
    * Loads the saved artifacts.
    * Sets up a FastAPI application with a `/predict_health_index` endpoint.
    * Defines Pydantic models for robust input validation.
    * The API processes incoming real-time data and returns a predicted Health Index.

## ⚙️ Getting Started

### Prerequisites

* Python 3.9 or higher
* Docker Desktop installed and running
* Git



### 1. Set Up the Data

1.  Download the [C-MAPSS Dataset](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/#turbofan).
2.  Unzip the file.
3.  Place `train_FD004.txt`, `test_FD004.txt`, and `RUL_FD004.txt` into the `data/` directory.

### 2. Run the ML Pipeline

These scripts must be run in order.

**a. Preprocess the Data:**
```bash
# Install dependencies for local scripts
pip install -r requirements.txt

# Run the preprocessing script
python 1_preprocessing_advanced.py
```
This will create `*.feather` files in your `data/` directory.

**b. Train the LSTM Model:**
```bash
python 2_train_lstm_advanced.py
```
This will save the trained model and helper files into the `saved_models/` directory.

### 3. Deploy the API with Docker

**a. Build the Docker Image:**
```bash
docker build -t project-sentinel-api .
```

**b. Run the Docker Container:**
```bash
docker run -p 8000:8000 --name sentinel-api project-sentinel-api
```
The API is now live and accessible at `http://localhost:8000`.

### 4. Using the API

You can send a `POST` request to the `/predict_health_index` endpoint. The API expects a JSON payload with a `sequence` of 30 sensor readings and the current `setting1` and `setting2`.

You can use the interactive API documentation (powered by Swagger UI) by navigating to **`http://localhost:8000/docs`** in your browser.

**Example `curl` Request:**
```bash
curl -X 'POST' \
  'http://localhost:8000/predict_health_index' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
    "sequence": [
        {
            "cycle": 150.0, "s2": 642.5, "s3": 1585.9, "s4": 1408.2, "s7": 553.7, "s8": 2388.0, "s9": 9049.2, "s11": 47.3, "s12": 521.8, "s13": 2388.1, "s14": 8133.5, "s15": 8.4, "s17": 393.0, "s20": 38.8, "s21": 23.3
        }
    ],
    "setting1": 25.0021,
    "setting2": 0.6203
}'
```
*(Note: For a real request, the `sequence` list must contain 30 full sensor reading objects.)*

## 📈 Model Performance

* **Final Mean Squared Error**: 0.008 (on Health Index prediction)
* **Key Achievement**: The model successfully generalizes across multiple unseen engines and operating conditions, making it a robust solution for real-world applications.
