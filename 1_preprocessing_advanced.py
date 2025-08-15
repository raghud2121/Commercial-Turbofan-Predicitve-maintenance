import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

def preprocess_data(data_path, is_train=True):
    """
    Loads, preprocesses, and calculates Health Index for the FD004 dataset.
    Normalizes sensor data based on operational conditions.
    """
    columns = ['engine_id', 'cycle', 'setting1', 'setting2', 'setting3'] + [f's{i}' for i in range(1, 22)]
    df = pd.read_csv(data_path, sep=' ', header=None, names=columns, index_col=False)
    df.drop(columns=[col for col in df.columns if 'Unnamed' in str(col)], inplace=True) # Drop unnamed columns
    
    # Drop columns with constant values
    df.drop(columns=['setting3', 's1', 's5', 's6', 's10', 's16', 's18', 's19'], inplace=True)

    op_settings = ['setting1', 'setting2']
    df['op_condition'] = df[op_settings].apply(lambda x: '_'.join(x.astype(str)), axis=1)

    sensor_cols = [col for col in df.columns if col.startswith('s')]
    scaler = MinMaxScaler()
    for condition, group in df.groupby('op_condition'):
        df.loc[group.index, sensor_cols] = scaler.fit_transform(group[sensor_cols])
    
    if is_train:
        max_cycles = df.groupby('engine_id')['cycle'].max().reset_index()
        max_cycles.columns = ['engine_id', 'max_cycle']
        
        df = pd.merge(df, max_cycles, on='engine_id', how='left')
        df['HI'] = (df['max_cycle'] - df['cycle']) / df['max_cycle']
        df.drop(columns=['max_cycle'], inplace=True)
        print("Training data preprocessed with Health Index.")
    else:
        print("Test data preprocessed.")
        
    return df

if __name__ == '__main__':
    if not os.path.exists('data'):
        os.makedirs('data')
        
    train_df = preprocess_data('data/train_FD004.txt', is_train=True)
    test_df = preprocess_data('data/test_FD004.txt', is_train=False)
    
    train_df.to_feather('data/train_FD004_processed.feather')
    test_df.to_feather('data/test_FD004_processed.feather')
    
    print("\nProcessed Training Data Head:")
    print(train_df.head())
    print(f"\nUnique Operating Conditions found: {train_df['op_condition'].nunique()}")
    print(f"\nShape of processed training data: {train_df.shape}")