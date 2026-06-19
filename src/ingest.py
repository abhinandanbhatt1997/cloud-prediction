import boto3
from botocore.client import Config

s3_client =  boto3.client(
    's3',
    endpoint_url = 'http://localhost:9000',
    aws_access_key_id = 'minioadmin',
    aws_secret_access_key = 'minioadminpassword',
    config= Config(signature_version = 's3v4'),
    region_name = 'us-eat-1'
)


def initialize_buckets():
    target_buckets = ['raw-landing', 'curated-features', 'model-artefacts']
    exisiting_buckets = [b['Name'] for b in s3_client.list_buckets().get('Buckets',[]) ]

    for bucket in target_buckets:
        if bucket not in exisiting_buckets:
            print("Creating local S3 bucket: {bucket}...")
            s3_client.create_bucket(Bucket=bucket)
        else:
            print(f"Bucket '{bucket}' already exists.")

if __name__ == "__main__":
    initialize_buckets()
    print("🎉 Local storage unit initialized successfully!")
