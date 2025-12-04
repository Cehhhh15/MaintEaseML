from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn
import traceback
from inference_fix import PredictiveMaintenanceSystem 

# Inisialisasi App & System
app = FastAPI(title="Predictive Maintenance API", version="2.1.0")
print("[INIT] Initializing AI System...")
ai_system = PredictiveMaintenanceSystem()

# 1. Definisi Input Schema
class SensorData(BaseModel):
    Product_ID: str = Field(..., alias="Product ID", example="M14860")
    Type: str = Field(..., example="M")
    Air_temperature: float = Field(..., alias="Air temperature [K]", example=300.1)
    Process_temperature: float = Field(..., alias="Process temperature [K]", example=310.6)
    Rotational_speed: int = Field(..., alias="Rotational speed [rpm]", example=1600)
    Torque: float = Field(..., alias="Torque [Nm]", example=50.5)
    Tool_wear: int = Field(..., alias="Tool wear [min]", example=180)

    class Config:
        populate_by_name = True
        json_schema_extra = {
            "example": {
                "Product ID": "L47181",
                "Type": "L",
                "Air temperature [K]": 298.2,
                "Process temperature [K]": 308.7,
                "Rotational speed [rpm]": 1408,
                "Torque [Nm]": 60.3,
                "Tool wear [min]": 210
            }
        }

# 2. Endpoint Prediction
@app.post("/predict")
def predict_machine_status(data: SensorData):
    try:
        # Konversi data input ke dictionary
        input_dict = data.dict(by_alias=True)
        
        # Panggil AI System (Inference)
        # Result berisi: diagnosis, risk_score, rul_prediction_days, dll.
        result = ai_system.predict(input_dict)
        
        # Cek jika inference error secara internal
        if result.get("status") == "error":
            raise HTTPException(status_code=500, detail=result.get("message"))

        # --- FIX 1: Ambil Key yang BENAR ('diagnosis' bukan 'diagnosis_machine_learning') ---
        # Jika key tidak ketemu, default ke 'Unknown' biar ketahuan kalau error
        diagnosis_raw = result.get("diagnosis", "Unknown") 
        risk = result.get("risk_score", 0)
        is_anomaly = result.get("is_anomaly", False)
        rul = result.get("rul_prediction_days", 0)

        # --- LOGIKA KEPUTUSAN (Threshold Kalibrasi) ---
        CRITICAL_THRESHOLD = 0.85 
        WARNING_THRESHOLD = 0.65 

        machine_status = "NORMAL"
        recommendation = ""
        
        # Logika 1: CRITICAL
        if risk > CRITICAL_THRESHOLD:
            machine_status = "CRITICAL"
            # Pastikan variabel diagnosis_raw dipakai di sini
            recommendation = f"BAHAYA TINGGI (Risk {risk:.1%}). Terdeteksi: {diagnosis_raw}. STOP MESIN & PERIKSA."
            
        # Logika 2: WARNING
        elif risk > WARNING_THRESHOLD or is_anomaly:
            machine_status = "WARNING"
            if risk > WARNING_THRESHOLD:
                recommendation = f"PERINGATAN (Risk {risk:.1%}). Indikasi awal: {diagnosis_raw}. Jadwalkan maintenance."
            else:
                recommendation = f"PERINGATAN SENSOR. Pola Anomali terdeteksi (Unusual Behavior). Cek kalibrasi sensor."
                
        # Logika 3: NORMAL
        else:
            machine_status = "NORMAL"
            recommendation = f"Mesin Sehat (Risk {risk:.1%}). Estimasi sisa umur {rul:.1f} hari."

        # --- FIX 2 & 3: Struktur Output Bersih & Tanpa Input Summary ---
        response = {
            "api_status": "success",           # Status API (200 OK)
            "machine_status": machine_status,  # Status Mesin (CRITICAL/WARNING/NORMAL)
            "recommendation": recommendation,  # Teks untuk user
            "metrics": {
                "risk_score": round(risk, 4),
                "anomaly_score": round(result.get("anomaly_score", 0), 4),
                "is_anomaly": is_anomaly,
                "rul_days": round(rul, 1),
                "diagnosis_detail": diagnosis_raw
            }
            # Kita TIDAK memasukkan input_summary ke sini
        }
            
        return response
    
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
    
    
    
# http://localhost:8000/docs