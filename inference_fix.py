import joblib
import numpy as np
import pandas as pd
import os
import json
import warnings
from tensorflow.keras.models import load_model

# Suppress Warnings (agar log API bersih)
warnings.filterwarnings("ignore", category=UserWarning)

class PredictiveMaintenanceSystem:
    def __init__(self, artifacts_path=None):
        # 1. Setup Path
        if artifacts_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            artifacts_path = os.path.join(base_dir, "artifacts")

        print(f"[INFO] Loading artifacts from: {artifacts_path}")

        try:
            # 2. Load Models & Scaler
            self.scaler = joblib.load(os.path.join(artifacts_path, "scaler_v1.pkl"))
            self.model_anomaly = load_model(os.path.join(artifacts_path, "anomaly_autoencoder.h5"))
            self.model_risk = joblib.load(os.path.join(artifacts_path, "risk_xgboost.pkl"))
            self.model_rul = joblib.load(os.path.join(artifacts_path, "rul_xgboost.pkl"))
            self.model_diag = joblib.load(os.path.join(artifacts_path, "diagnostic_xgboost.pkl"))
            
            # 3. Load Metadata & Mapping
            with open(os.path.join(artifacts_path, "diagnostic_mapping.json"), "r") as f:
                self.diag_mapping = json.load(f)

            # Load Threshold (dengan fallback)
            meta_path = os.path.join(artifacts_path, "model_metadata.json")
            if os.path.exists(meta_path):
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                    self.anomaly_threshold = meta.get("threshold", 0.045)
            else:
                self.anomaly_threshold = 0.045
                print("[WARN] Metadata not found, using default threshold 0.045")

            # 4. Define Expected Columns (Harus urut sesuai Training saat fit Scaler)
            self.expected_columns = [
                'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 
                'Torque [Nm]', 'Tool wear [min]', 'Power', 'Type_H', 'Type_L', 'Type_M', 
                'Temp_Delta', 'Torque_Speed_Ratio'
            ]
            # Catatan: Pastikan urutan list di atas SAMA PERSIS dengan fitur saat training scaler.
            # Jika berbeda, hasil scaling akan kacau. 
            # (Saya sesuaikan urutannya berdasarkan notebook preprocessing Anda sebelumnya)
            
            # Load Feature Columns Order dari Artifacts (Best Practice)
            feat_col_path = os.path.join(artifacts_path, "feature_columns.json")
            if os.path.exists(feat_col_path):
                 with open(feat_col_path, "r") as f:
                    self.expected_columns = json.load(f)
            
            print(f"[INFO] System Ready. Threshold: {self.anomaly_threshold}")

        except FileNotFoundError as e:
            print(f"[ERROR] Artifact not found: {e}")
            raise

    def preprocess_input(self, data: dict):
        """
        Mengubah dictionary input menjadi DataFrame yang siap untuk model.
        Melakukan Feature Engineering dan Encoding.
        """
        # Safety: Isi default 0 jika sensor ada yang mati/missing
        required_raw_cols = ['Air temperature [K]', 'Process temperature [K]', 
                             'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
        
        for col in required_raw_cols:
            if col not in data:
                data[col] = 0 # Default value logic
        
        df = pd.DataFrame([data])
        
        # A. Feature Engineering (Fisika)
        df['Temp_Delta'] = df['Process temperature [K]'] - df['Air temperature [K]']
        df['Power'] = df['Torque [Nm]'] * df['Rotational speed [rpm]'] * (2 * np.pi / 60)
        df['Torque_Speed_Ratio'] = df['Torque [Nm]'] / (df['Rotational speed [rpm]'] + 1e-6)
        
        # B. One Hot Encoding Type
        # Reset semua ke 0 dulu
        df['Type_L'] = 0
        df['Type_M'] = 0
        df['Type_H'] = 0
        
        # Set 1 sesuai input
        type_val = data.get('Type', 'L') # Default L jika tidak ada
        if f'Type_{type_val}' in df.columns:
            df[f'Type_{type_val}'] = 1
            
        # C. Reorder Columns & Fill Missing
        # Ini memastikan kolom DataFrame sama persis dengan yang diharapkan Scaler
        df_final = pd.DataFrame()
        for col in self.expected_columns:
            if col in df.columns:
                df_final[col] = df[col]
            else:
                df_final[col] = 0.0 # Zero padding untuk kolom yang hilang
                
        return df_final

    def predict(self, input_data: dict):
        try:
            # ... (Bagian 1: Preprocess, Scaling, Anomaly, Risk Prediction SAMA SEPERTI SEBELUMNYA) ...
            
            # 1. Preprocess & Scaling
            X_df_ordered = self.preprocess_input(input_data)
            X_scaled_array = self.scaler.transform(X_df_ordered)
            
            # 2. Anomaly Detection
            reconstructions = self.model_anomaly.predict(X_scaled_array, verbose=0)
            mse = np.mean(np.power(X_scaled_array - reconstructions, 2), axis=1)[0]
            is_anomaly = bool(mse > self.anomaly_threshold)
            
            # 3. Risk Prediction
            X_df_scaled = pd.DataFrame(X_scaled_array, columns=self.expected_columns)
            clean_cols = X_df_scaled.columns.str.replace(r'[\[\]<]', '', regex=True).str.replace(' ', '_')
            X_df_scaled.columns = clean_cols
            risk_prob = self.model_risk.predict_proba(X_df_scaled)[:, 1][0]
            
            # 4. RUL & Raw Data Prep
            X_df_raw_clean = X_df_ordered.copy()
            X_df_raw_clean.columns = clean_cols
            rul_days = self.model_rul.predict(X_df_raw_clean)[0]
            rul_days = max(0.0, float(rul_days))

            # --- PERBAIKAN LOGIKA DIAGNOSIS (BUSINESS LOGIC) ---
            
            final_status = "Healthy"
            diag_label = "N/A" # Default jika sehat
            
            # KASUS 1: RISIKO TINGGI (Prioritas Utama)
            if risk_prob > 0.5:
                final_status = "Critical"
                # Jalankan Diagnostik hanya jika benar-benar berisiko
                diag_id = self.model_diag.predict(X_df_raw_clean)[0]
                diag_label = self.diag_mapping.get(str(int(diag_id)), "Unknown Failure")
                
            # KASUS 2: RISIKO RENDAH, TAPI ANOMALI (False Alarm / Gejala Awal)
            elif is_anomaly:
                final_status = "Warning"
                diag_label = "Unusual Behavior (Check Sensors)" 
                # Kita TIDAK menjalankan model diagnostik agar tidak muncul "Tool Wear Failure" palsu
                
            # KASUS 3: SEHAT
            else:
                final_status = "Normal"
                diag_label = "System Healthy"

            # --- RETURN RESULT ---
            return {
                "status": "success",
                "machine_status": final_status, # Field baru untuk Dashboard (Critical/Warning/Normal)
                "is_anomaly": is_anomaly,
                "anomaly_score": float(mse),
                "risk_score": float(risk_prob),
                "rul_prediction_days": float(rul_days),
                "diagnosis": diag_label,
                "input_summary": {
                    "type": input_data.get('Type'),
                    "wear": input_data.get('Tool wear [min]')
                }
            }
            
        except Exception as e:
            return {
                "status": "error",
                "message": str(e)
            }

# --- TEST BLOCK ---
if __name__ == "__main__":
    # Inisialisasi System (Load Model sekali saja di awal)
    system = PredictiveMaintenanceSystem()
    
    # Kasus 1: Normal
    data_normal = {
        "UDI": 1, "Product ID": "M14860", "Type": "M", 
        "Air temperature [K]": 298.1, "Process temperature [K]": 308.6, 
        "Rotational speed [rpm]": 1551, "Torque [Nm]": 42.8, "Tool wear [min]": 0
    }

    # Kasus 2: Bahaya (Tool Wear Tinggi + Torsi Tinggi)
    data_danger = {
        "UDI": 66, "Product ID": "L47181", "Type": "L", 
        "Air temperature [K]": 298.2, "Process temperature [K]": 308.7, 
        "Rotational speed [rpm]": 1408, "Torque [Nm]": 60.3, "Tool wear [min]": 210
    }
    
    print("\n[TEST] Prediksi Data Normal:")
    print(json.dumps(system.predict(data_normal), indent=2))
    
    print("\n[TEST] Prediksi Data Bahaya:")
    print(json.dumps(system.predict(data_danger), indent=2))