from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import custom_object_scope
import os

def phm_score(y_true, y_pred):
    from tensorflow.keras import backend as K
    d = y_pred - y_true
    return K.mean(K.exp(K.relu(d) / 10.0) - 1.0) + K.mean(K.exp(-K.relu(-d) / 13.0) - 1.0)

lstm_model, scaler, opc_columns = None, None, None
try:
    with custom_object_scope({'phm_score': phm_score}):
        lstm_model = load_model('saved_models/lstm_advanced_model.h5')
    scaler = joblib.load('saved_models/lstm_advanced_scaler.pkl')
    opc_columns = joblib.load('saved_models/opc_columns.pkl')
    print("Advanced model, scaler, and columns loaded.")
except Exception as e:
    print(f"Error loading model/scaler: {e}")

class SensorReading(BaseModel):
    cycle: float; s2: float; s3: float; s4: float; s7: float; s8: float; s9: float
    s11: float; s12: float; s13: float; s14: float; s15: float; s17: float; s20: float; s21: float

class PredictionRequest(BaseModel):
    sequence: list[SensorReading]
    setting1: float
    setting2: float

app = FastAPI(title="Project Sentinel API")

@app.get("/")
def read_root():
    return {"message": "Welcome to the Project Sentinel Predictive Maintenance API."}

@app.post("/predict_health_index")
def predict_hi(data: PredictionRequest):
    if not all([lstm_model, scaler, opc_columns]):
        raise HTTPException(status_code=503, detail="Model not loaded.")
    if len(data.sequence) != 30:
        raise HTTPException(status_code=400, detail="Sequence must be 30 steps long.")

    try:
        df = pd.DataFrame([reading.dict() for reading in data.sequence])
        
        main_features = ['cycle'] + [col for col in df.columns if col.startswith('s')]
        df[main_features] = scaler.transform(df[main_features])
        
        op_condition_name = f"{data.setting1}_{data.setting2}"
        opc_df = pd.DataFrame(0, index=np.arange(len(df)), columns=opc_columns)
        
        matching_opc_col = f"opc_{op_condition_name}"
        if matching_opc_col in opc_df.columns:
            opc_df[matching_opc_col] = 1
        
        full_features = pd.concat([df, opc_df], axis=1)
        
        input_array = full_features.to_numpy().reshape(1, 30, -1)
        prediction = lstm_model.predict(input_array)
        
        return {"predicted_health_index": round(float(prediction[0][0]), 4)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")