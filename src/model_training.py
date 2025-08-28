import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import joblib
import yaml

def load_config():
    """Load configuration from YAML file"""
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    return config

def train_arima_model(y_train, order=(2, 1, 2), seasonal_order=(1, 1, 1, 24)):
    """Train ARIMA model"""
    print("Training ARIMA model...")
    model = SARIMAX(
        y_train, 
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    model_fit = model.fit(disp=False)
    return model_fit

def train_lstm_model(X_train, y_train, X_val, y_val, config):
    """Train LSTM model"""
    print("Training LSTM model...")
    
    # Get model parameters from config
    lstm_params = config['model']['lstm_params']
    
    # Build model
    model = Sequential()
    model.add(LSTM(
        units=lstm_params['units'],
        activation=lstm_params['activation'],
        recurrent_activation=lstm_params['recurrent_activation'],
        dropout=lstm_params['dropout'],
        recurrent_dropout=lstm_params['recurrent_dropout'],
        return_sequences=True,
        input_shape=(X_train.shape[1], X_train.shape[2])
    ))
    model.add(LSTM(
        units=lstm_params['units'] // 2,
        activation=lstm_params['activation'],
        recurrent_activation=lstm_params['recurrent_activation'],
        dropout=lstm_params['dropout'],
        recurrent_dropout=lstm_params['recurrent_dropout'],
        return_sequences=False
    ))
    model.add(Dense(units=lstm_params['units'] // 4, activation='relu'))
    model.add(Dropout(lstm_params['dropout']))
    model.add(Dense(1))
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lstm_params['learning_rate']),
        loss='mse',
        metrics=['mae']
    )
    
    # Define callbacks
    callbacks = [
        EarlyStopping(
            patience=config['training']['early_stopping_patience'],
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            patience=config['training']['reduce_lr_patience'],
            factor=0.5
        )
    ]
    
    # Train model
    history = model.fit(
        X_train, y_train,
        epochs=lstm_params['epochs'],
        batch_size=lstm_params['batch_size'],
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history

def evaluate_model(model, X_test, y_test, model_type='lstm'):
    """Evaluate model performance"""
    if model_type == 'lstm':
        y_pred = model.predict(X_test).flatten()
    else:  # ARIMA
        y_pred = model.forecast(steps=len(y_test))
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    metrics = {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'MAPE': mape
    }
    
    return metrics, y_pred

def plot_training_history(history):
    """Plot training history for LSTM model"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot loss
    ax1.plot(history.history['loss'], label='Training Loss')
    ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # Plot MAE
    ax2.plot(history.history['mae'], label='Training MAE')
    ax2.plot(history.history['val_mae'], label='Validation MAE')
    ax2.set_title('Model MAE')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAE')
    ax2.legend()
    
    plt.tight_layout()
    return fig

def plot_predictions(y_true, y_pred, title='Model Predictions'):
    """Plot true values vs predictions"""
    plt.figure(figsize=(12, 6))
    plt.plot(y_true.values, label='True Values', alpha=0.7)
    plt.plot(y_pred, label='Predictions', alpha=0.7)
    plt.title(title)
    plt.xlabel('Time')
    plt.ylabel('Load')
    plt.legend()
    plt.grid(True)
    return plt