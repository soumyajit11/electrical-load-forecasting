import pandas as pd
import numpy as np
from pandas.tseries.holiday import USFederalHolidayCalendar

def add_datetime_features(df):
    """Add datetime-based features to the dataset"""
    df = df.copy()
    
    # Extract time-based features
    df['hour'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek
    df['day_of_month'] = df.index.day
    df['month'] = df.index.month
    df['year'] = df.index.year
    df['weekend'] = (df.index.dayofweek >= 5).astype(int)
    
    # Add cyclical encoding for hour and day_of_week
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    return df

def add_holiday_features(df, country='US'):
    """Add holiday indicators to the dataset"""
    df = df.copy()
    
    # Create holiday calendar
    if country == 'US':
        cal = USFederalHolidayCalendar()
        holidays = cal.holidays(start=df.index.min(), end=df.index.max())
    
    # Mark holidays
    df['holiday'] = df.index.isin(holidays).astype(int)
    
    # Mark days before and after holidays
    df['day_before_holiday'] = (df.index + pd.Timedelta(days=1)).isin(holidays).astype(int)
    df['day_after_holiday'] = (df.index - pd.Timedelta(days=1)).isin(holidays).astype(int)
    
    return df

def add_lag_features(df, target_col, lags=[24, 48, 72, 168]):
    """Add lag features to the dataset"""
    df = df.copy()
    
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
    
    return df

def add_rolling_features(df, target_col, windows=[24, 72, 168]):
    """Add rolling statistics to the dataset"""
    df = df.copy()
    
    for window in windows:
        df[f'{target_col}_rolling_mean_{window}'] = df[target_col].rolling(window=window).mean()
        df[f'{target_col}_rolling_std_{window}'] = df[target_col].rolling(window=window).std()
    
    return df

def create_all_features(df, target_col, include_holidays=True):
    """Create all features for the dataset"""
    df = add_datetime_features(df)
    
    if include_holidays:
        df = add_holiday_features(df)
    
    df = add_lag_features(df, target_col)
    df = add_rolling_features(df, target_col)
    
    # Drop rows with NaN values created by lag/rolling features
    df.dropna(inplace=True)
    
    return df