import boto3
import pandas as pd
import numpy as np
import io
import pickle
from datetime import datetime, timedelta
from botocore.client import Config


s3_client =  boto3.client(
    's3',
    endpoint_url = 'http://localhost:9000',
    aws_access_key_id = 'minioadmin',
    aws_secret_access_key = 'minioadminpassword',
    config= Config(signature_version = 's3v4'),
    region_name = 'us-eat-1'
)


def generate_synthetic_weather_data(days=30):
    print(f"Generating {days} report of hourly weather telemetry...")
    start_date = datetime.now() - timedelta(days=days)
    date_range = [start_date + timedelta(hours=i) for i in range(days*24)]
    base_temp = 20 + 5*np.sin(2*np.pi*np.array([d.hour for d in date_range])/24)
    temperature = base_temp + np.random.normal(0,1.5,size=len(date_range))
    humidity = np.clip(80 - 4 * (temperature - 20) + np.random.normal(0, 5, size=len(date_range)), 10, 100)
    pressure = 1013.25 + np.random.normal(0,3,size=len(date_range))

    df = pd.DataFrame({
        'timestamp': [d.isoformat() for d in date_range],
        'temperature_c': temperature,
        'humidity_percent': humidity,
        'barometric_pressure_hpa': pressure
    })
    df.loc[df.sample(frac=0.05).index,'humidity_percent'] = np.nan
    df.loc[df.sample(n=3).index, 'tempeature_c'] = 999.0

    return df

def generate_synthetic_satellite_images(days=30):
    print(f"Generating matching synthetic cloud matrices...")
    num_frames = days*24

    image_sequence = np.random.randint(0,255,size=(num_frames,32,32),dtype=np.uint8)
    return image_sequence


def upload_to_local_s3():
    days = 30
    weather_df = generate_synthetic_weather_data(days)
    csv_buffer = io.StringIO()
    weather_df.to_csv(csv_buffer, index=False)

    s3_client.put_object(
        Bucket='raw-landing',
        Key='weather_telemetry.csv',
        Body=csv_buffer.getvalue()
    )
    print("✅Uploaded raw text data: 'raw_landing/weather_telemetrt.csv'")
    image_data = generate_synthetic_satellite_images(days)
    image_buffer = io.BytesIO(pickle.dumps(image_data))

    s3_client.put_object(
        Bucket = 'raw-landing',
        Key = 'satellite_cloud_frames.pkl',
        Body = image_buffer.getvalue()
    )
    print("✅ Uploaded raw matrix data: 'raw_landing/satellite_cloud_frames.pkl'")

if __name__ == "__main__" :
    upload_to_local_s3()
    print("Mock Dataset loaded into your local landing data lake")
