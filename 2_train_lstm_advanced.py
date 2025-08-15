import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow.keras.backend as K
import joblib
import os

def phm_score(y_true, y_pred):
    d = y_pred - y_true
    return K.mean(K.exp(K.relu(d) / 10.0) - 1.0) + K.mean(K.exp(-K.relu(-d) / 13.0) - 1.0)

def create_sequences(data, seq_length, feature_cols, target_col):
    sequences, labels = [], []
    for engine_id, group in data.groupby('engine_id'):
        features = group[feature_cols].values
        target = group[target_col].values
        for i in range(len(features) - seq_length + 1):
            sequences.append(features[i:i + seq_length])
            labels.append(target[i + seq_length - 1])
    return np.array(sequences), np.array(labels)

if __name__ == '__main__':
    if not os.path.exists('saved_models'):
        os.makedirs('saved_models')

    df = pd.read_feather('data/train_FD004_processed.feather')

    op_condition_dummies = pd.get_dummies(df['op_condition'], prefix='opc')
    df = pd.concat([df, op_condition_dummies], axis=1)
    
    sensor_cols = [col for col in df.columns if col.startswith('s')]
    opc_cols = [col for col in df.columns if col.startswith('opc')]
    feature_cols = ['cycle'] + sensor_cols + opc_cols
    target_col = 'HI'
    
    scaler = MinMaxScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    sequence_length = 30
    X, y = create_sequences(df, sequence_length, feature_cols, target_col)
    
    print(f"Shape of sequence data (X): {X.shape}")

    model = Sequential([
        Input(shape=(sequence_length, X.shape[2])),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=[phm_score])
    model.summary()

    print("Training Advanced LSTM model...")
    early_stopper = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    model.fit(X, y, epochs=50, batch_size=256, validation_split=0.2, callbacks=[early_stopper], verbose=1)

    model.save('saved_models/lstm_advanced_model.h5')
    joblib.dump(scaler, 'saved_models/lstm_advanced_scaler.pkl')
    joblib.dump(opc_cols, 'saved_models/opc_columns.pkl')
    
    print("Advanced LSTM model training complete.")