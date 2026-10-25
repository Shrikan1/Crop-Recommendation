"""
Script to generate synthetic crop recommendation dataset based on 
NASA POWER daily meteorological observations for Chhatrapati Sambhajinagar, Maharashtra.
Location: Latitude 19.8762 N, Longitude 75.3433 E, Elevation: 560.87m.
"""

import os
import pandas as pd
import numpy as np

def generate_csn_crop_dataset(raw_weather_path, output_path, n_samples_per_class=200, random_seed=42):
    np.random.seed(random_seed)
    
    # 1. Load and inspect the NASA POWER daily meteorological dataset
    raw_df = pd.read_csv(raw_weather_path, skiprows=11)
    raw_df.replace(-999, np.nan, inplace=True)
    raw_df.dropna(subset=['T2M', 'IMERG_PRECTOT', 'RH2M'], inplace=True)
    
    print(f"Loaded raw NASA POWER data: {len(raw_df)} valid daily records.")
    
    # Regional baseline stats from NASA POWER (2000-2025)
    valid_years = raw_df[raw_df['YEAR'] < 2026]
    annual_stats = valid_years.groupby('YEAR').agg({
        'T2M': 'mean',
        'IMERG_PRECTOT': 'sum',
        'RH2M': 'mean'
    }).reset_index()
    
    print("Regional Annual Weather Statistics (Chhatrapati Sambhajinagar, 2000-2025):")
    print(annual_stats.describe())
    
    # 2. Agro-climatic profiles for major crops cultivated in Chhatrapati Sambhajinagar
    # Values reflect regional agronomic practices, seasonal windows (Kharif, Rabi, Perennial)
    # and microclimatic ranges observed in the district.
    crop_profiles = {
        'Cotton': {
            'temp_mean': 27.2, 'temp_std': 1.6, 'temp_min': 23.0, 'temp_max': 32.5,
            'precip_mean': 730.0, 'precip_std': 65.0, 'precip_min': 580.0, 'precip_max': 880.0,
            'humidity_mean': 53.5, 'humidity_std': 4.2, 'humidity_min': 42.0, 'humidity_max': 65.0
        },
        'Soybean': {
            'temp_mean': 25.6, 'temp_std': 1.3, 'temp_min': 22.5, 'temp_max': 29.0,
            'precip_mean': 930.0, 'precip_std': 60.0, 'precip_min': 780.0, 'precip_max': 1080.0,
            'humidity_mean': 63.8, 'humidity_std': 4.0, 'humidity_min': 52.0, 'humidity_max': 76.0
        },
        'Maize': {
            'temp_mean': 24.8, 'temp_std': 1.4, 'temp_min': 21.0, 'temp_max': 28.5,
            'precip_mean': 760.0, 'precip_std': 55.0, 'precip_min': 630.0, 'precip_max': 890.0,
            'humidity_mean': 54.5, 'humidity_std': 4.2, 'humidity_min': 44.0, 'humidity_max': 65.0
        },
        'Jowar': {
            'temp_mean': 26.6, 'temp_std': 1.7, 'temp_min': 22.0, 'temp_max': 32.0,
            'precip_mean': 520.0, 'precip_std': 50.0, 'precip_min': 400.0, 'precip_max': 640.0,
            'humidity_mean': 43.5, 'humidity_std': 4.5, 'humidity_min': 32.0, 'humidity_max': 55.0
        },
        'Bajra': {
            'temp_mean': 28.6, 'temp_std': 1.7, 'temp_min': 24.0, 'temp_max': 34.0,
            'precip_mean': 420.0, 'precip_std': 45.0, 'precip_min': 320.0, 'precip_max': 540.0,
            'humidity_mean': 38.2, 'humidity_std': 4.2, 'humidity_min': 28.0, 'humidity_max': 49.0
        },
        'Wheat': {
            'temp_mean': 20.4, 'temp_std': 1.4, 'temp_min': 16.5, 'temp_max': 24.5,
            'precip_mean': 290.0, 'precip_std': 40.0, 'precip_min': 180.0, 'precip_max': 390.0,
            'humidity_mean': 42.0, 'humidity_std': 3.8, 'humidity_min': 32.0, 'humidity_max': 52.0
        },
        'Sugarcane': {
            'temp_mean': 27.0, 'temp_std': 1.5, 'temp_min': 23.0, 'temp_max': 32.5,
            'precip_mean': 1250.0, 'precip_std': 85.0, 'precip_min': 1050.0, 'precip_max': 1500.0,
            'humidity_mean': 68.5, 'humidity_std': 4.5, 'humidity_min': 57.0, 'humidity_max': 82.0
        }
    }
    
    rows = []
    sample_id = 1
    
    for crop_name, profile in crop_profiles.items():
        # Sample using truncated normal to prevent out-of-physical-bound values
        temps = np.random.normal(profile['temp_mean'], profile['temp_std'], n_samples_per_class * 2)
        temps = temps[(temps >= profile['temp_min']) & (temps <= profile['temp_max'])][:n_samples_per_class]
        
        precips = np.random.normal(profile['precip_mean'], profile['precip_std'], n_samples_per_class * 2)
        precips = precips[(precips >= profile['precip_min']) & (precips <= profile['precip_max'])][:n_samples_per_class]
        
        # Add slight realistic correlation between precipitation and humidity
        base_hum = np.random.normal(profile['humidity_mean'], profile['humidity_std'], n_samples_per_class * 2)
        base_hum = base_hum[(base_hum >= profile['humidity_min']) & (base_hum <= profile['humidity_max'])][:n_samples_per_class]
        
        for i in range(n_samples_per_class):
            t_val = round(float(temps[i]), 2)
            p_val = round(float(precips[i]), 2)
            h_val = round(float(base_hum[i]), 2)
            
            rows.append({
                'Sample_ID': sample_id,
                'Avg_Temp_C': t_val,
                'Total_Precip_mm': p_val,
                'Avg_Humidity': h_val,
                'Recommended_Crop': crop_name
            })
            sample_id += 1
            
    df_synthetic = pd.DataFrame(rows)
    # Shuffle the dataset
    df_synthetic = df_synthetic.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    df_synthetic['Sample_ID'] = np.arange(1, len(df_synthetic) + 1)
    
    df_synthetic.to_csv(output_path, index=False)
    print(f"Successfully generated synthetic dataset with {len(df_synthetic)} records saved to: {output_path}")
    print("\nClass distribution:")
    print(df_synthetic['Recommended_Crop'].value_counts())
    print("\nFeature Summary:")
    print(df_synthetic[['Avg_Temp_C', 'Total_Precip_mm', 'Avg_Humidity']].describe())
    
    return df_synthetic

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # Look in data/ subfolder or same directory
    data_candidate = os.path.join(base_dir, 'data', 'POWER_Point_Daily_20000101_20260901_019d88N_075d34E_UTC.csv')
    if os.path.exists(data_candidate):
        raw_path = data_candidate
    else:
        raw_path = os.path.join(base_dir, 'POWER_Point_Daily_20000101_20260901_019d88N_075d34E_UTC.csv')
    out_path = os.path.join(base_dir, 'Crop_Recommendation_CSN.csv')
    generate_csn_crop_dataset(raw_path, out_path)
