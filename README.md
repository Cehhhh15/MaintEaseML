# MaintEase - Machine Learning Engine

MaintEase adalah aplikasi Predictive Maintenance Copilot berbasis AI untuk memudahkan manajemen pemeliharaan (maintenance) mesin industri. Aplikasi ini mampu mendeteksi anomali pada aset kritis secara real-time dari data sensor, sekaligus memberikan skor risiko kerusakan dengan akurasi tinggi. Melalui dashboard intuitif dan chat copilot berbahasa natural, teknisi dapat dengan mudah mengetahui mesin mana yang paling berisiko serta mendapatkan rekomendasi tindakan perbaikan secara instan. Dengan MaintEase, tim O&M beralih dari pola reaktif menjadi prediktif, sehingga unplanned downtime dan biaya perbaikan darurat dapat ditekan secara signifikan.

Ini adalah repository khusus untuk komponen **Machine Learning & AI** dari proyek **MaintEase** (Predictive Maintenance Copilot). Repository ini berisi kode untuk eksplorasi data (EDA), preprocessing, pelatihan model, serta implementasi REST API untuk inferensi menggunakan **FastAPI**.

---

## Arsitektur Model

Sistem ini tidak menggunakan satu model tunggal, melainkan arsitektur **4-Model Modular** untuk memberikan wawasan yang komprehensif:

1.  **Model 1: Anomaly Detection (Autoencoder)**
    - **Tujuan:** Mendeteksi perilaku sensor yang tidak wajar (_outlier_).
    - **Metode:** _Unsupervised Deep Learning_ (Keras/TensorFlow). Melatih model pada data normal untuk mengenali penyimpangan.
2.  **Model 2: Risk Scoring (XGBoost Classifier)**
    - **Tujuan:** Menghitung probabilitas kegagalan mesin (0-100%).
    - **Metode:** _Supervised Learning_ dengan _SMOTE_ untuk menangani _imbalanced data_.
3.  **Model 3: Diagnostic Model (XGBoost Multiclass)**
    - **Tujuan:** Mengidentifikasi penyebab kerusakan (misal: _Power Failure_, _Overstrain_).
    - **Metode:** Klasifikasi Multikelas berdasarkan pola fitur fisik.
4.  **Model 4: RUL Prediction (XGBoost Regressor)**
    - **Tujuan:** Mengestimasi sisa waktu operasional mesin (dalam hari).
    - **Metode:** Regresi pada data mesin yang masih beroperasi (Target=0) dengan pendekatan _degradasi sintetik_.

---

## Teknologi & Library

| Kategori            | Teknologi                                 |
| :------------------ | :---------------------------------------- |
| **Framework ML**    | TensorFlow (Keras), XGBoost, Scikit-learn |
| **Data Processing** | Pandas, NumPy, Imbalanced-learn (SMOTE)   |
| **API Server**      | FastAPI, Uvicorn                          |
| **Serialization**   | Joblib                                    |
| **Deployment**      | Railway (Procfile)                        |

---

## Struktur Repository

```text
MaintEase-ML/
├── artifacts/                  # Model tersimpan (.pkl, .h5) & Metadata JSON
│   ├── anomaly_autoencoder.h5
│   ├── diagnostic_mapping.json
│   ├── diagnostic_xgboost.pkl
│   ├── feature_columns.json
│   ├── model_metadata.json
│   ├── risk_model_metadata.json
│   ├── risk_xgboost.pkl
│   ├── rul_model_metadata.json
│   ├── rul_xgboost.pkl
│   └── scaler_v1.pkl
│
├── Notebooks/                  # Jupyter Notebooks (Eksperimen & Training)
│   ├── 01_Data_Understanding_EDA.ipynb
│   ├── 02_Preprocessing.ipynb
│   ├── 03_Anomaly_Detection.ipynb
│   ├── 04_Predictive_Risk.ipynb
│   ├── 05_Diagnostic_Model.ipynb
│   └── 06_Regression_Model.ipynb
│
├── dataset/                    # Data mentah (tidak diupload)
│   └── predictive_maintenance.csv
│
├── main.py                     # Entry point FastAPI Server
├── Inference_func.py           # Class logic untuk load model & predict
├── requirements.txt            # Dependensi Python
├── Procfile                    # Konfigurasi Start Railway
├── runtime.txt                 # Versi Python (3.11.6)
└── README.md                   # Dokumentasi
```

## Petunjuk Setup Environment

### 1. Cara Menjalankan Server Lokal

1.  **Clone Repository**

    ```bash
    git clone https://github.com/Cehhhh15/MaintEaseML.git
    cd MaintEaseML
    ```

2.  **Buat Virtual Environment**

    ```bash
    py -3.11 -m venv venv
    # Windows:
    venv\Scripts\activate
    # Mac/Linux:
    source venv/bin/activate
    ```

3.  **Install Dependensi**

    ```bash
    pip install -r requirements.txt
    ```

4.  **Menjalankan Program**
    ```
    uvicorn main:app --reload
    ```
5.  **Endpoint**
    ```
    http://localhost:8000/predict
    ```

### 2. Dokumentasi API & Cara Testing

1. **Akses Swagger UI:**
   FastAPI menyediakan dokumentasi interaktif. Buka browser dan kunjungi:
   `    http://localhost:8000/docs
   `

2. **Contoh Request (Endpoint `/predict`)**
   Anda bisa mencoba mengirim request **POST** ke `http://localhost:8000/predict` dengan format JSON berikut:

   ```json
   {
     "Product ID": "L47181",
     "Type": "L",
     "Air temperature [K]": 298.2,
     "Process temperature [K]": 308.7,
     "Rotational speed [rpm]": 1408,
     "Torque [Nm]": 60.3,
     "Tool wear [min]": 210
   }
   ```

3. **Contoh Response**
   Sistem akan mengembalikan status kesehatan mesin:
   ````{
   "api_status": "success",
   "machine_status": "CRITICAL",
   "recommendation": "BAHAYA TINGGI (Risk 99.7%). Terdeteksi: Overstrain Failure. STOP MESIN & PERIKSA.",
   "metrics": {
       "risk_score": 0.9974,
       "is_anomaly": true,
       "rul_days": 14.5,
       "diagnosis_detail": "Overstrain Failure"
       }
   }```
   ````

## Download Model

Repository ini sudah menyertakan model yang siap pakai di folder `artifacts/`.
Namun, jika Anda mengalami kendala saat clone, Anda dapat mengunduh model backup di sini:

**[\[Link Google Drive Folder Artifacts\]](https://drive.google.com/drive/folders/1qZDE9SSwKOdKSdRQloT5Lga0Qycjlgu6?usp=sharing)**

---

## Kontribusi

Terima kasih atas minat Anda berkontribusi ke MaintEase!

---

## Pengembang

**Tim MaintEase**
GitHub: [@aryo04](https://github.com/aryo04) [@Cehhhh15](https://github.com/Cehhhh15) [@gadingrdtya](https://github.com/gadingrdtya) [@isminilam](https://github.com/isminilam) [@Maurennn](https://github.com/Maurennn)

---
