# Regional Crop Recommendation System

An AI-driven agro-climatic crop recommendation system designed for **Chhatrapati Sambhajinagar (Aurangabad), Maharashtra**, featuring an interactive modern web dashboard and a machine learning backend API.

---

## 📁 Project Architecture

```
crop/
├── backend/                                   # Flask ML API & Model Training
│   ├── app.py                                 # Flask server (endpoints: /predict, /health)
│   ├── crop_rf_model.joblib                   # Serialized Random Forest Classifier
│   ├── Crop_Recommendation_CSN.csv           # Regional agro-climatic dataset (1,400 samples)
│   ├── train_rf_model.py                      # Model training & validation script
│   ├── generate_dataset.py                    # Dataset generator using NASA POWER observations
│   ├── test_web_app.py                        # Automated API testing suite
│   ├── requirements.txt                       # Python dependencies
│   ├── README.md                              # Backend documentation
│   ├── Chapter_5_Experimental_Results_and_Discussions.md  # Research & experimental results
│   └── data/
│       └── POWER_Point_Daily_20000101_20260901_019d88N_075d34E_UTC.csv  # NASA POWER raw weather data
│
├── frontend/                                  # React + Vite Dashboard
│   ├── src/                                   # React source components & styles
│   ├── public/                                # Public assets & crop imagery
│   ├── package.json                           # Node.js dependencies & scripts
│   ├── vite.config.js                         # Vite configuration & API proxy
│   └── index.html                             # Single page application entrypoint
│
├── .gitignore                                 # Git ignore patterns (.venv, node_modules, etc.)
└── README.md                                  # Repository documentation
```

---

## 🌾 Supported Crops (Chhatrapati Sambhajinagar Region)

1. **Cotton (Kapus)** – Kharif cash crop (deep black cotton soil)
2. **Soybean** – Leading Kharif oilseed & legume
3. **Maize (Makka)** – Dual food grain & livestock fodder
4. **Jowar (Sorghum)** – Drought-hardy staple grain (Maldandi)
5. **Bajra (Pearl Millet)** – Semi-arid dryland cereal
6. **Wheat (Gahu)** – Cool-season irrigated Rabi cereal
7. **Sugarcane (Oos)** – High water-demand perennial cash crop

---

## 🚀 Quick Start Guide

### 1. Backend Setup

```bash
# Navigate to backend directory
cd backend

# (Optional) Create and activate a Python virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install required dependencies
pip install -r requirements.txt

# Run the Flask backend server (starts on http://127.0.0.1:5000)
python app.py
```

To run the automated backend test suite:
```bash
python test_web_app.py
```

### 2. Frontend Setup

```bash
# Open a new terminal and navigate to frontend directory
cd frontend

# Install node dependencies
npm install

# Start the Vite development server
npm run dev
```

Open `http://localhost:5173` in your browser. The Vite development proxy will forward `/predict` and `/health` requests directly to `http://127.0.0.1:5000`.

---

## 🧪 Model Performance

- **Model:** Regularized Random Forest Classifier (`n_estimators=100`, `max_depth=8`)
- **Accuracy:** ~92.14% (stratified test split)
- **5-Fold Cross Validation:** ~90.29% ± 1.60%
