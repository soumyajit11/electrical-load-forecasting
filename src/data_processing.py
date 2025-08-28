import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import yaml
import os

def load_config():
    """Load configuration from YAML file"""
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    return config

def load_data(file_path):
    """Load and preprocess electricity load data"""
    df = pd.read_csv(file_path)
    
    # Ensure datetime column is properly formatted
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'])
        df.set_index('datetime', inplace=True)
    elif 'date' in df.columns and 'hour' in df.columns:
        df['datetime'] = pd.to_datetime(df['date'] + ' ' + df['hour'].astype(str) + ':00:00')
        df.set_index('datetime', inplace=True)
    
    # Sort by datetime
    df.sort_index(inplace=True)
    
    return df

def handle_missing_values(df, method='interpolate'):
    """Handle missing values in the time series"""
    if method == 'interpolate':
        df = df.interpolate(method='linear')
    elif method == 'ffill':
        df = df.ffill()
    elif method == 'bfill':
        df = df.bfill()
    
    # Drop any remaining NaN values
    df.dropna(inplace=True)
    
    return df

def train_val_test_split(df, target_col, test_size=0.2, val_size=0.1):
    """Split data into train, validation, and test sets"""
    # Calculate sizes
    total_size = test_size + val_size
    test_val_size = test_size + val_size
    
    # First split: separate test+val from train
    train_df, test_val_df = train_test_split(
        df, test_size=test_val_size, shuffle=False
    )
    
    # Second split: separate test from val
    val_df, test_df = train_test_split(
        test_val_df, test_size=test_size/test_val_size, shuffle=False
    )
    
    # Extract target variable
    y_train = train_df[target_col]
    y_val = val_df[target_col]
    y_test = test_df[target_col]
    
    # Extract features
    X_train = train_df.drop(columns=[target_col])
    X_val = val_df.drop(columns=[target_col])
    X_test = test_df.drop(columns([target_col]))
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def create_sequences(X, y, sequence_length):
    """Create sequences for LSTM training"""
    X_seq, y_seq = [], []
    
    for i in range(len(X) - sequence_length):
        X_seq.append(X.iloc[i:(i + sequence_length)].values)
        y_seq.append(y.iloc[i + sequence_length])
    
    return np.array(X_seq), np.array(y_seq)