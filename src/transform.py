import boto3
import pandas as pd
import numpy as np
import io
import pickle
from botocore.client import Config


s3_client =  boto3.client(
    's3',
    endpoint_url = 'http://localhost:9000',
    aws_access_key_id = 'minioadmin',
    aws_secret_access_key = 'minioadminpassword',
    config= Config(signature_version = 's3v4'),
    region_name = 'us-eat-1'
)


def download_raw_data():
    print("📥 Fetching raw data assets from S# 'raw-landing'...")

    # Download Tabular Weather Data
    csv_obj = s3_client.get_object(Bucket='raw-landing',Key='weather_telemetry.csv')
    weather_df = pd.read_csv(io.BytesIO(csv_obj['Body'].read()))

    #download SAtellite Pickle Frames
    pkl_obj = s3_client.get_object(Bucket='raw-landing', Key='satellite_cloud_frames.pkl')
    image_frames = pickle.loads(pkl_obj['Body'].read())

    return weather_df, image_frames

def clean_and_transform_telemetry(df):
    print(f"🛠️ Processing tablular telemetry (Cleaning, Imputing, Featuree Engineering)...")

    # 1. Handle Outliers (Capping the 999°C sensor failures)
    # If temp is > 60°C (impossible for normal cloud coverage), replace with the dataset median
    median_temp = df.loc[df['temperature_c'] < 60, 'temperature_c'].median()
    df.loc[df['temperature_c']>60, 'temperature_c'] = median_temp
    print("-> Outliers handled and capped via baseline median.")

    df['humidity_percent'] = df['humidity_percent'].ffill().bfill()
    print("-> Missing Sensor values imputed via forward/backward fill.")

    df['pressure_lag_3h'] = df['barometric_pressure_hpa'].shift(3).bfill()
    return df

def upload_curated_assets(clean_df, image_frames):
    print("📤 Compressing and uploading optimized assets to 'curated-features'...")

    parquet_buffer = io.BytesIO()
    clean_df.to_parquet(parquet_buffer, index = False, engine='pyarrow')
    s3_client.put_object(
        Bucket = 'curated-features',
        Key='clean_weather_telemetry.parquet',
        Body = parquet_buffer.getvalue()
    )
    print("✅ Created and Saved : 'curated-features/clean_weather_telemetry.parquet'")

    normalized_images = image_frames.astype(np.float32)/ 255.0
    image_buffer  =  io.BytesIO()
    np.save(image_buffer, normalized_images)

    s3_client.put_object(
        Bucket='curated-features',
        Key='normalized_satellite_stream.npy',
        Body=image_buffer.getvalue()
    )
    print("   ✅ Created and saved: 'curated-features/normalized_satellite_stream.npy'")

if __name__ ==  "__main__":

    raw_df, raw_images = download_raw_data()
    processed_df  = clean_and_transform_telemetry(raw_df)
    upload_curated_assets(processed_df, raw_images)
    print("🎉 ETL Complete! Your feature store contains clean, optimized assets.")
