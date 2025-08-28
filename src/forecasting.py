import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def predict_future(model, df, target_col, steps=24, model_type='lstm', sequence_length=24):
    """Generate future predictions"""
    if model_type == 'arima':
        # For ARIMA, we can directly forecast
        forecast = model.forecast(steps=steps)
        return forecast
    
    elif model_type == 'lstm':
        # For LSTM, we need to create sequences
        # Use the last sequence_length data points to predict the next step
        last_sequence = df.iloc[-sequence_length:].values
        scaler = MinMaxScaler()
        last_sequence_scaled = scaler.fit_transform(last_sequence)
        
        predictions = []
        current_sequence = last_sequence_scaled.copy()
        
        for _ in range(steps):
            # Reshape for LSTM input
            current_sequence_reshaped = current_sequence.reshape(1, sequence_length, -1)
            
            # Predict next value
            next_pred = model.predict(current_sequence_reshaped, verbose=0)[0, 0]
            predictions.append(next_pred)
            
            # Update sequence
            next_features = np.zeros_like(current_sequence[0])
            next_features[0] = next_pred  # Assuming target is first column
            
            current_sequence = np.vstack([current_sequence[1:], next_features])
        
        # Inverse transform predictions
        # Create a dummy array for inverse transformation
        dummy_array = np.zeros((len(predictions), df.shape[1]))
        dummy_array[:, 0] = predictions
        predictions_inv = scaler.inverse_transform(dummy_array)[:, 0]
        
        return predictions_inv