import pandas as pd
import numpy as np

def generate_sample_data():
    """Generate synthetic electricity load data for testing"""
    dates = pd.date_range(start='2015-01-01', end='2018-12-31', freq='H')
    n = len(dates)
    
    # Base load pattern
    base_load = 1000  # MW
    
    # Seasonal component (higher in winter and summer)
    seasonal = 200 * np.sin(2 * np.pi * (dates.dayofyear / 365.25))
    
    # Weekly pattern (lower on weekends)
    weekly = np.where(dates.dayofweek < 5, 50, -100)
    
    # Daily pattern (peak during day, low at night)
    daily = 300 * np.sin(2 * np.pi * (dates.hour / 24) - np.pi/2)
    
    # Random noise
    noise = np.random.normal(0, 50, n)
    
    # Combine all components
    load = base_load + seasonal + weekly + daily + noise
    
    # Create DataFrame
    df = pd.DataFrame({'datetime': dates, 'load': load})
    df.set_index('datetime', inplace=True)
    
    return df

# Generate and save sample data
sample_data = generate_sample_data()
sample_data.to_csv('data/raw/electricity_load.csv')