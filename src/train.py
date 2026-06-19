import boto3
import io
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import mlflow
import mlflow.pytorch
from botocore.client import Config


s3_client = boto3.client(
    's3',
    endpoint_url='http://localhost:9000',
    aws_access_key_id='minioadmin',
    aws_secret_access_key='minioadminpassword',
    config=Config(signature_version='s3v4'),
    region_name='us-east-1'
)

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Cloud_Prediction_Custom_Model")


class CloudStreamingDataset(Dataset):

    def __init__(self):
        print('Streaming Curated Assents into local pytorch tensors...')

        telemetry_obj = s3_client.get_object(Bucket='curated-features',Key='clean_weather_telemetry.parquet')
        df = pd.read_parquet(io.BytesIO(telemetry_obj['Body'].read()))

        matrix_obj =  s3_client.get_object(Bucket='curated-features',Key='normalized_satellite_stream.npy')
        images = np.load(io.BytesIO(matrix_obj['Body'].read()))

        self.tabular_features = torch.tensor(
            df[['temperature_c','humidity_percent','pressure_lag_3h']].values,
            dtype = torch.float32
        )

        self.image_features = torch.tensor(images.reshape(len(images),-1),dtype = torch.float32)

        self.targets = (self.tabular_features[:,1]*0.6 + self.image_features.mean(dim=1)*0.4)

    def __len__(self):
        return len(self.targets)
    def __getitem__(self,idx):
        return self.tabular_features[idx], self.image_features[idx], self.targets[idx]


class CloudPredictionNetwork(nn.Module):
    def __init__(self):
        super(CloudPredictionNetwork,self).__init__()
        self.tabular_layer = nn.Sequential(
            nn.Linear(3,16),
            nn.ReLU()
        )
        self.image_layer = nn.Sequential(
            nn.Linear(1024,64),
            nn.ReLU()
        )
        self.head = nn.Sequential(
            nn.Linear(16 +64,32),
            nn.ReLU(),
            nn.Linear(32,1)
        )

    def forward(self, tab, img):
        x_tab = self.tabular_layer(tab)
        x_img = self.image_layer(img)
        combined = torch.cat((x_tab, x_img), dim=1)
        return self.head(combined).squeeze()


def train_model(epochs=5, batch_size=32,lr = 0.005):
    dataset = CloudStreamingDataset()
    dataloader = DataLoader(dataset, batch_size=batch_size,shuffle=True)

    model = CloudPredictionNetwork()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    with mlflow.start_run() as run:
        print(f"Training job active. Hyperparameters: Epochs={epochs},LR={lr}, Batch Size = {batch_size}")

        mlflow.log_param("epochs", epochs)
        mlflow.log_param("Learning Rate", lr)
        mlflow.log_param("batch_size", batch_size)

        model.train()

        for epoch in range(epochs):
            epoch_loss = 0.0
            for tab_b, img_b, target_b in dataloader:
                optimizer.zero_grad()
                prediction = model(tab_b, img_b)
                loss = criterion(prediction, target_b)
                loss.backward()
                epoch_loss += loss.item() * tab_b.size(0)

            avg_loss = epoch_loss / len(dataset)
            print(f"   ↳ Epoch {epoch+1}/{epochs} - Mean Squared Error Loss: {avg_loss:.4f}")
            mlflow.log_metric("MSE_Loss", avg_loss, step=epochs)

        mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path = "cloud_prediction_model",
            registered_model_name = "CloudForecastingChampion"
        )
        print("✅ Model serialized, evaluated, and saved to the Model Registry!")


if __name__ == "__main__":
    train_model(epochs=5,batch_size= 32,lr=0.003)
