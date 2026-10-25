# Regional Crop Recommendation System: Chhatrapati Sambhajinagar, Maharashtra

A dedicated, standalone machine learning-based agro-climatic crop recommendation system developed specifically for **Chhatrapati Sambhajinagar (Aurangabad), Maharashtra**.

---

## Directory Overview

This entire project is completely isolated within this directory (`crop_recommendation_system_csn`), without modifying or relying on legacy files:

```
crop_recommendation_system_csn/
├── generate_dataset.py                       # Generates synthetic dataset from NASA POWER daily observations
├── Crop_Recommendation_CSN.csv              # Synthetic dataset (1,400 records, 7 regional crops)
├── train_rf_model.py                         # Trains Random Forest classifier, evaluates metrics & saves model
├── crop_rf_model.joblib                      # Serialized Random Forest model artifact
├── app.py                                   # Flask web server with input validation and modern UI
├── test_web_app.py                           # Automated test suite executing all 7 cases in Table 5.2
├── Chapter_5_Experimental_Results_and_Discussions.md  # Complete Chapter 5 thesis document with actual metrics
└── README.md                                # System documentation
```

---

## 1. Agro-Climatic Dataset Generation

The dataset is derived from 26+ years of daily meteorological observations from NASA's POWER Project (MERRA-2 and IMERG satellites) centered on Chhatrapati Sambhajinagar (Latitude: 19.8762° N, Longitude: 75.3433° E, Elevation: 560.87 m).

The 7 crops represent the primary agricultural patterns of the district:
- **Cotton (Kapus)** – Leading Kharif cash crop (black cotton soil)
- **Soybean** – Leading Kharif oilseed
- **Maize (Makka)** – Versatile food grain and fodder crop
- **Jowar (Sorghum)** – Traditional drought-hardy staple (Maldandi)
- **Bajra (Pearl Millet)** – Semi-arid dryland cereal
- **Wheat (Gahu)** – Cool-season irrigated Rabi cereal
- **Sugarcane (Oos)** – High-water perennial cash crop (Godavari / Jayakwadi basin)

To regenerate the dataset:
```bash
python generate_dataset.py
```

---

## 2. Model Training & Evaluation

The system trains a regularized **Random Forest Classifier** (`n_estimators=100`, `max_depth=8`, `random_state=42`):
- **Training Set:** 1,120 records (80%)
- **Test Set:** 280 records (20%, stratified)
- **Test Accuracy:** **92.14%**
- **Precision (Macro/Weighted):** **92.21%**
- **Recall (Macro/Weighted):** **92.14%**
- **F1-Score (Macro/Weighted):** **92.15%**
- **5-Fold Cross Validation:** **90.29% ± 1.60%**

To train and evaluate:
```bash
python train_rf_model.py
```

---

## 3. Web Application & Functional Testing

### Running the Web Server
```bash
python app.py
```
Open `http://127.0.0.1:5005` in your browser to interact with the prediction UI.

### Running the Automated Test Suite (Table 5.2)
```bash
python test_web_app.py
```
This executes all 7 scenarios (valid inputs, missing fields, nonnumeric strings, negative precipitation, invalid humidity, out-of-range warnings, and model failure simulation) and verifies HTTP codes and responses.

---

## 4. Chapter 5 Report
The complete chapter report with all filled values, tables, confusion matrix analysis, and regional discussion is available at:
[`Chapter_5_Experimental_Results_and_Discussions.md`](Chapter_5_Experimental_Results_and_Discussions.md)
