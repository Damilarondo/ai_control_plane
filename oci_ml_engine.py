import os
import json
import sqlite3
import pandas as pd
import logging
from datetime import datetime, timezone
from sklearn.ensemble import IsolationForest
import oci

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

DB_PATH = os.path.join(os.path.dirname(__file__), "control_plane.db")

class PredictiveMLEngine:
    def __init__(self):
        self.model = IsolationForest(contamination=0.05, random_state=42)
        self.is_trained = False
        
        # Try to initialize OCI Anomaly Detection Client
        try:
            import oci
            import oci.ai_anomaly_detection
            # Assumes OCI config is correctly mapped in ~/.oci/config or instance principals
            config = oci.config.from_file() if os.path.exists(os.path.expanduser("~/.oci/config")) else {}
            # Fallback to Instance Principals if config is empty but we are on OCI
            if not config:
                signer = oci.auth.signers.InstancePrincipalsSecurityTokenSigner()
                self.oci_ai_client = oci.ai_anomaly_detection.AnomalyDetectionClient({}, signer=signer)
                logging.info("Initialized OCI Anomaly Detection Client via Instance Principals.")
            else:
                self.oci_ai_client = oci.ai_anomaly_detection.AnomalyDetectionClient(config)
                logging.info("Initialized OCI Anomaly Detection Client via Config file.")
        except Exception as e:
            logging.warning(f"Could not initialize OCI SDK, falling back to local Scikit-Learn IsolationForest. Error: {e}")
            self.oci_ai_client = None

    def load_metrics_data(self) -> pd.DataFrame:
        """Loads telemetry metrics from the SQLite database."""
        try:
            conn = sqlite3.connect(DB_PATH)
            query = "SELECT timestamp, cpu_percent, memory_percent, disk_percent, net_io_total, process_count FROM system_metrics ORDER BY timestamp ASC"
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            if df.empty:
                return df
                
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)
            return df
        except Exception as e:
            logging.error(f"Failed to load metrics: {e}")
            return pd.DataFrame()

    def train_local_model(self):
        """Trains the local IsolationForest anomaly detection model."""
        df = self.load_metrics_data()
        if len(df) < 50:
            logging.info("Not enough data to train the ML model. Waiting for more metrics (need >= 50).")
            return False
            
        logging.info(f"Training ML Model with {len(df)} historical metric records...")
        
        # We use CPU, Memory, Disk, Network, and Process Count as our primary predictive features
        X = df[['cpu_percent', 'memory_percent', 'disk_percent', 'net_io_total', 'process_count']].fillna(0)
        
        # Fit the IsolationForest
        self.model.fit(X)
        self.is_trained = True
        logging.info("Local ML Model Training Complete.")
        return True

    def train_oci_model(self, compartment_id: str, project_id: str):
        """
        Stub for training the model remotely on OCI Anomaly Detection service.
        Requires uploading the dataset to Object Storage and creating a DataAsset.
        """
        if not self.oci_ai_client:
            logging.error("Cannot train OCI model; OCI client not initialized.")
            return False
            
        logging.info("Starting Enterprise Training Workflow on OCI Anomaly Detection Service...")
        # Workflow:
        # 1. Upload `df` to OCI Object Storage
        # 2. Create DataAsset pointing to Object Storage
        # 3. Create Model using DataAsset
        # 4. Wait for Model to become ACTIVE
        logging.info("Warning: Real OCI automated training requires prior Object Storage bucket configuration.")
        return True

    def predict_latest_status(self):
        """Scans the most recent metrics and predicts if a failure is imminent."""
        if not self.is_trained:
            # Try to train it just in time
            if not self.train_local_model():
                return {"status": "insufficient_data", "message": "Gathering more telemetry data..."}

        df = self.load_metrics_data()
        if df.empty:
            return {"status": "error", "message": "No data"}
            
        # Get the latest 5 minutes of data to look for immediate pre-crash patterns
        latest_data = df.tail(5)
        X_latest = latest_data[['cpu_percent', 'memory_percent', 'disk_percent', 'net_io_total', 'process_count']].fillna(0)
        
        # Predict: 1 = Normal, -1 = Anomaly
        predictions = self.model.predict(X_latest)
        anomaly_scores = self.model.score_samples(X_latest)
        
        # If the majority of the last 5 readings are anomalies, we predict an imminent crash
        is_failing = sum(predictions == -1) >= 3
        
        avg_score = anomaly_scores.mean()
        
        # Translate the IsolationForest score into a human-readable "Health Score" (0-100)
        # score_samples returns negative values, where lower (more negative) is more anomalous.
        health_index = max(0, min(100, int((avg_score + 1.0) * 100))) # rudimentary mapping
        
        # Determine specific warnings
        warnings = []
        if latest_data['cpu_percent'].mean() > 90:
            warnings.append("Critical CPU saturation detected.")
        if latest_data['memory_percent'].mean() > 90:
            warnings.append("Memory exhaustion imminent (OOM predicted).")
            
        prediction_result = {
            "status": "warning" if is_failing else "healthy",
            "health_score": health_index,
            "predicted_failure": "Yes" if is_failing else "No",
            "warnings": warnings,
            "timestamp": datetime.now(timezone.utc).isoformat()
        }
        
        if is_failing:
            logging.warning(f"ML ENGINE PREDICTION: Imminent system failure detected! Score: {health_index}")
            
        return prediction_result

if __name__ == "__main__":
    engine = PredictiveMLEngine()
    engine.train_local_model()
    print(json.dumps(engine.predict_latest_status(), indent=2))
