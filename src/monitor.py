import pandas as pd
import json
import io
import boto3
from botocore.client import Config
from evidently import Report
from evidently.presets import DataDriftPreset

s3_client = boto3.client(
    's3',
    endpoint_url='http://localhost:9000',
    aws_access_key_id='minioadmin',
    aws_secret_access_key='minioadminpassword',
    config=Config(signature_version='s3v4'),
    region_name='us-east-1'
)

def load_baseline_and_production_data():
    telemetry_obj=s3_client.get_object(Bucket='curated-features',Key='clean_weather_telemetry.parquet')
    baseline_df=pd.read_parquet(io.BytesIO(telemetry_obj['Body'].read()))
    features=['temperature_c','humidity_percent', 'pressure_lag_3h']
    baseline_df= baseline_df[features]

    captured_inputs = []

    try:
        with open("data/inference_data_capture.jsonl", "r") as f :
            for line in f:
                log= json.loads(line)
                captured_inputs.append(log["inputs"])
        production_df = pd.DataFrame(captured_inputs)
    except FileNotFoundError:
        print("❌ No API log captures found. Please make sure you send a few test requests to the server first!")
        return None, None

    return baseline_df, production_df


def run_drift_analysis():
    reference, current = load_baseline_and_production_data()
    if reference is None or current is None:
        return
    print(f"Evaluating Features for Evaluatiing Data Drift...")

    data_drift_report= 	Report(metrics=[DataDriftPreset()])

    snapshot =  data_drift_report.run(reference_data=reference, current_data=current)

    report_dict = json.loads(snapshot.json())

    dataset_drift = False
    drift_share = 0.0

    for metric in report_dict.get("metrics", []):
        # Look for metric results whether nested under 'result' or flattened
        metric_data = metric.get("result", metric)
        if "dataset_drift" in metric_data:
            dataset_drift = metric_data["dataset_drift"]
            drift_share = metric_data.get("drift_share", 0.0)
            break

    print(f"Drift Share Score: {drift_share:.2%}")

    if dataset_drift:
        print("🚨 ALERT: Significant Data Drift Detected! (Simulating CloudWatch Alarm Trigger")
        print("🔄 Action Required: Kick off SageMaker Pipeline to retrain model on new data.")

    else:
        print("✅ System Healthy: No significant feature drift detected in current inference window.")
        snapshot.save_html("data/data_drift_report.html")
        print("📁 Visual report saved to 'data/data_drift_report.html'")

if __name__ == "__main__" :

    run_drift_analysis()
