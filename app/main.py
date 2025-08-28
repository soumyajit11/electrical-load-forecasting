import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import joblib
import yaml
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_processing import load_data, handle_missing_values
from feature_engineering import create_all_features
from forecasting import predict_future

# Page configuration
st.set_page_config(
    page_title="AI-Powered Electrical Load Forecasting",
    page_icon="⚡",
    layout="wide"
)

# Load configuration
@st.cache_resource
def load_config():
    with open("../config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    return config

# Load data
@st.cache_data
def load_cached_data(file_path):
    return load_data(file_path)

# Load model
@st.cache_resource
def load_cached_model(model_path):
    return joblib.load(model_path)

# Main app
def main():
    st.title("⚡ AI-Powered Electrical Load Forecasting")
    st.markdown("""
    This application predicts future electricity demand using advanced machine learning models.
    """)
    
    # Load configuration
    config = load_config()
    
    # Sidebar
    st.sidebar.header("Settings")
    
    # Model selection
    model_option = st.sidebar.selectbox(
        "Select Model",
        ("LSTM", "ARIMA")
    )
    
    # Date input for prediction
    prediction_date = st.sidebar.date_input(
        "Select date for prediction",
        datetime.now() + timedelta(days=1)
    )
    
    # Load data
    data_path = config['data']['raw_path']
    try:
        df = load_cached_data(data_path)
        st.sidebar.success("Data loaded successfully")
    except Exception as e:
        st.sidebar.error(f"Error loading data: {e}")
        return
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["Data Overview", "Model Training", "Forecasting"])
    
    with tab1:
        st.header("Data Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Raw Data")
            st.dataframe(df.head())
            
            st.subheader("Data Statistics")
            st.write(df.describe())
        
        with col2:
            st.subheader("Time Series Plot")
            fig = px.line(df, x=df.index, y=df.columns[0], title="Electricity Load Over Time")
            st.plotly_chart(fig, use_container_width=True)
            
            # Seasonality analysis
            st.subheader("Daily Pattern")
            df['hour'] = df.index.hour
            daily_pattern = df.groupby('hour').mean()
            fig = px.line(daily_pattern, x=daily_pattern.index, y=daily_pattern.columns[0], 
                         title="Average Daily Load Pattern")
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.header("Model Training")
        
        if st.button("Train Models"):
            with st.spinner("Training models... This may take a while."):
                try:
                    # Preprocess data
                    df_processed = handle_missing_values(df)
                    target_col = df_processed.columns[0]
                    
                    # Create features
                    df_features = create_all_features(df_processed, target_col)
                    
                    # Split data
                    from data_processing import train_val_test_split
                    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
                        df_features, target_col, 
                        test_size=config['data']['test_size'],
                        val_size=config['data']['val_size']
                    )
                    
                    # Create sequences for LSTM
                    from data_processing import create_sequences
                    X_train_seq, y_train_seq = create_sequences(
                        X_train, y_train, config['data']['sequence_length']
                    )
                    X_val_seq, y_val_seq = create_sequences(
                        X_val, y_val, config['data']['sequence_length']
                    )
                    X_test_seq, y_test_seq = create_sequences(
                        X_test, y_test, config['data']['sequence_length']
                    )
                    
                    # Train models
                    from model_training import train_arima_model, train_lstm_model, evaluate_model
                    
                    # Train ARIMA
                    arima_model = train_arima_model(
                        y_train, 
                        order=config['model']['arima_params']['order'],
                        seasonal_order=config['model']['arima_params']['seasonal_order']
                    )
                    
                    # Train LSTM
                    lstm_model, history = train_lstm_model(
                        X_train_seq, y_train_seq, X_val_seq, y_val_seq, config
                    )
                    
                    # Evaluate models
                    arima_metrics, arima_pred = evaluate_model(
                        arima_model, X_test, y_test, 'arima'
                    )
                    lstm_metrics, lstm_pred = evaluate_model(
                        lstm_model, X_test_seq, y_test_seq, 'lstm'
                    )
                    
                    # Display results
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("ARIMA Results")
                        st.metric("MAE", f"{arima_metrics['MAE']:.2f}")
                        st.metric("RMSE", f"{arima_metrics['RMSE']:.2f}")
                        st.metric("MAPE", f"{arima_metrics['MAPE']:.2f}%")
                    
                    with col2:
                        st.subheader("LSTM Results")
                        st.metric("MAE", f"{lstm_metrics['MAE']:.2f}")
                        st.metric("RMSE", f"{lstm_metrics['RMSE']:.2f}")
                        st.metric("MAPE", f"{lstm_metrics['MAPE']:.2f}%")
                    
                    # Save models
                    joblib.dump(arima_model, "../models/trained_models/arima_model.pkl")
                    lstm_model.save("../models/trained_models/lstm_model.h5")
                    st.success("Models trained and saved successfully!")
                    
                except Exception as e:
                    st.error(f"Error training models: {e}")
    
    with tab3:
        st.header("Load Forecasting")
        
        # Check if models exist
        arima_path = "../models/trained_models/arima_model.pkl"
        lstm_path = "../models/trained_models/lstm_model.h5"
        
        if os.path.exists(arima_path) and os.path.exists(lstm_path):
            # Load models
            arima_model = load_cached_model(arima_path)
            lstm_model = load_cached_model(lstm_path)
            
            # Make prediction
            if st.button("Generate Forecast"):
                with st.spinner("Generating forecast..."):
                    try:
                        # Preprocess data
                        df_processed = handle_missing_values(df)
                        target_col = df_processed.columns[0]
                        
                        # Create features
                        df_features = create_all_features(df_processed, target_col)
                        
                        # Generate forecast
                        if model_option == "ARIMA":
                            forecast = predict_future(
                                arima_model, df_features, target_col, 
                                steps=24, model_type='arima'
                            )
                        else:
                            forecast = predict_future(
                                lstm_model, df_features, target_col, 
                                steps=24, model_type='lstm',
                                sequence_length=config['data']['sequence_length']
                            )
                        
                        # Create forecast dataframe
                        forecast_dates = pd.date_range(
                            start=prediction_date,
                            periods=24,
                            freq='H'
                        )
                        forecast_df = pd.DataFrame({
                            'datetime': forecast_dates,
                            'forecast': forecast
                        }).set_index('datetime')
                        
                        # Display results
                        st.subheader(f"Load Forecast for {prediction_date}")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.dataframe(forecast_df)
                            
                            peak_hour = forecast_df.idxmax()[0]
                            peak_load = forecast_df.max()[0]
                            st.metric("Peak Load Hour", peak_hour.strftime('%H:%M'))
                            st.metric("Peak Load", f"{peak_load:.2f} MW")
                        
                        with col2:
                            fig = px.line(forecast_df, x=forecast_df.index, y='forecast', 
                                         title="24-Hour Load Forecast")
                            st.plotly_chart(fig, use_container_width=True)
                    
                    except Exception as e:
                        st.error(f"Error generating forecast: {e}")
        else:
            st.warning("Please train the models first in the 'Model Training' tab.")

if __name__ == "__main__":
    main()