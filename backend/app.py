"""
Flask Web Application for Regional Crop Recommendation System
Serving Chhatrapati Sambhajinagar, Maharashtra.
"""

import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

app = Flask(__name__)
allowed_origins = [
    origin.strip()
    for origin in os.environ.get('FRONTEND_ORIGINS', 'http://localhost:5173').split(',')
    if origin.strip()
]
CORS(app, origins=allowed_origins)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'crop_rf_model.joblib')

# Training bounds for Chhatrapati Sambhajinagar region
TRAINING_BOUNDS = {
    'temp': {'min': 15.0, 'max': 36.0, 'unit': '°C'},
    'precip': {'min': 150.0, 'max': 1600.0, 'unit': 'mm'},
    'humidity': {'min': 25.0, 'max': 85.0, 'unit': '%'}
}

# Crop agronomic metadata for Chhatrapati Sambhajinagar
CROP_METADATA = {
    'Cotton': {
        'season': 'Kharif',
        'type': 'Cash Crop / Fiber',
        'soil': 'Medium to deep black cotton soil (Regur)',
        'description': 'Major commercial crop of Chhatrapati Sambhajinagar district requiring warm temperatures and moderate rainfall.'
    },
    'Soybean': {
        'season': 'Kharif',
        'type': 'Oilseed & Legume',
        'soil': 'Well-drained fertile loamy to black soils',
        'description': 'Leading Kharif oilseed in Marathwada, requires consistent monsoon moisture and moderate temperatures.'
    },
    'Maize': {
        'season': 'Kharif / Rabi',
        'type': 'Cereal / Fodder',
        'soil': 'Deep, well-aerated fertile loam',
        'description': 'High-yield grain and livestock fodder, adaptable across moderate rainfall and temperature regimes.'
    },
    'Jowar': {
        'season': 'Rabi / Kharif',
        'type': 'Food Grain / Staple Cereal',
        'soil': 'Clayey to medium soils with moisture retention',
        'description': 'Drought-hardy staple grain of Maharashtra (Maldandi variety), highly suited for dryland Marathwada farming.'
    },
    'Bajra': {
        'season': 'Kharif',
        'type': 'Millet / Dryland Cereal',
        'soil': 'Light, sandy to gravelly loams',
        'description': 'Highly drought and heat tolerant pearl millet grown extensively in semi-arid talukas of the district.'
    },
    'Wheat': {
        'season': 'Rabi',
        'type': 'Winter Food Grain',
        'soil': 'Fertile clay loams with good irrigation',
        'description': 'Cool-season Rabi crop grown under assured canal or tubewell irrigation across the district.'
    },
    'Sugarcane': {
        'season': 'Perennial (12-18 months)',
        'type': 'Cash Crop / Sugar',
        'soil': 'Deep heavy alluvial and black soils with drainage',
        'description': 'Water-intensive perennial crop cultivated in the Godavari and Jayakwadi irrigation command zones.'
    }
}

# Model loader helper
def load_rf_model(path=MODEL_PATH):
    try:
        if not os.path.exists(path):
            return None, "Model file not found on disk."
        model = joblib.load(path)
        return model, None
    except Exception as e:
        return None, str(e)

model, model_error = load_rf_model()

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy' if model is not None else 'degraded',
        'model_loaded': model is not None,
        'region': 'Chhatrapati Sambhajinagar, Maharashtra'
    }), 200 if model is not None else 500

@app.route('/predict', methods=['POST'])
def predict():
    # 7. Model-loading or prediction failure check
    if model is None:
        return jsonify({
            'status': 'error',
            'error': f'Model-loading failure: Trained classifier is unavailable ({model_error}).'
        }), 500

    data = request.get_json(force=True, silent=True)
    if data is None:
        return jsonify({
            'status': 'error',
            'error': 'Missing input: No JSON payload received.'
        }), 400

    # 2. Missing input check
    required_fields = ['temp', 'precip', 'humidity']
    for field in required_fields:
        if field not in data or data[field] is None or str(data[field]).strip() == "":
            return jsonify({
                'status': 'error',
                'error': f"Missing input: Required parameter '{field}' is missing."
            }), 400

    # 3. Nonnumeric input check
    numeric_vals = {}
    for field in required_fields:
        try:
            numeric_vals[field] = float(data[field])
        except (ValueError, TypeError):
            return jsonify({
                'status': 'error',
                'error': f"Nonnumeric input: Parameter '{field}' with value '{data[field]}' is not a valid number."
            }), 400

    temp = numeric_vals['temp']
    precip = numeric_vals['precip']
    humidity = numeric_vals['humidity']

    # 4. Negative precipitation check
    if precip < 0:
        return jsonify({
            'status': 'error',
            'error': f"Negative precipitation rejected: Precipitation value {precip} mm cannot be negative."
        }), 400

    # 5. Humidity boundary check (below 0% or above 100%)
    if humidity < 0 or humidity > 100:
        return jsonify({
            'status': 'error',
            'error': f"Invalid humidity rejected: Relative humidity {humidity}% must be between 0% and 100%."
        }), 400

    # 6. Input outside documented training range check
    range_warnings = []
    if temp < TRAINING_BOUNDS['temp']['min'] or temp > TRAINING_BOUNDS['temp']['max']:
        range_warnings.append(
            f"Temperature ({temp}°C) is outside regional training range [{TRAINING_BOUNDS['temp']['min']}-{TRAINING_BOUNDS['temp']['max']}°C]."
        )
    if precip < TRAINING_BOUNDS['precip']['min'] or precip > TRAINING_BOUNDS['precip']['max']:
        range_warnings.append(
            f"Precipitation ({precip} mm) is outside regional training range [{TRAINING_BOUNDS['precip']['min']}-{TRAINING_BOUNDS['precip']['max']} mm]."
        )
    if humidity < TRAINING_BOUNDS['humidity']['min'] or humidity > TRAINING_BOUNDS['humidity']['max']:
        range_warnings.append(
            f"Humidity ({humidity}%) is outside regional training range [{TRAINING_BOUNDS['humidity']['min']}-{TRAINING_BOUNDS['humidity']['max']}%]."
        )

    # 1. Prediction execution
    try:
        input_df = pd.DataFrame([{
            'Avg_Temp_C': temp,
            'Total_Precip_mm': precip,
            'Avg_Humidity': humidity
        }])

        pred_class = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        class_confidences = {
            cls: round(float(prob) * 100, 2)
            for cls, prob in zip(model.classes_, probabilities)
        }
        max_conf = round(float(max(probabilities)) * 100, 2)

        meta = CROP_METADATA.get(pred_class, {})

        response_payload = {
            'status': 'success',
            'recommended_crop': pred_class,
            'recommendation': pred_class,
            'confidence_percent': max_conf,
            'all_class_probabilities': class_confidences,
            'crop_season': meta.get('season', 'General'),
            'crop_type': meta.get('type', 'Agricultural Crop'),
            'recommended_soil': meta.get('soil', 'Regional black soil'),
            'agronomic_advisory': meta.get('description', ''),
            'district': 'Chhatrapati Sambhajinagar, Maharashtra'
        }

        if range_warnings:
            response_payload['warning'] = (
                "Input outside documented training range: " + " ".join(range_warnings) +
                " Recommendations may have reduced agronomic validity. Please verify inputs."
            )
            response_payload['out_of_range'] = True

        return jsonify(response_payload), 200

    except Exception as e:
        return jsonify({
            'status': 'error',
            'error': f'Prediction execution failure: {str(e)}'
        }), 500

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Smart Crop Recommendation System | Chhatrapati Sambhajinagar</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-dark: #0f172a;
            --card-bg: rgba(30, 41, 59, 0.75);
            --border-color: rgba(255, 255, 255, 0.1);
            --primary: #10b981;
            --primary-glow: rgba(16, 185, 129, 0.25);
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --error-red: #ef4444;
            --warning-amber: #f59e0b;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Outfit', sans-serif; }
        body {
            background: radial-gradient(circle at top right, #1e293b, #0f172a 70%);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 40px 20px;
        }
        .container {
            width: 100%;
            max-width: 800px;
        }
        header {
            text-align: center;
            margin-bottom: 35px;
        }
        .badge {
            background: rgba(16, 185, 129, 0.15);
            color: #34d399;
            padding: 6px 16px;
            border-radius: 9999px;
            font-size: 0.85rem;
            font-weight: 600;
            display: inline-block;
            margin-bottom: 12px;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        h1 { font-size: 2.2rem; font-weight: 700; margin-bottom: 8px; letter-spacing: -0.5px; }
        p.subtitle { color: var(--text-muted); font-size: 1.05rem; }
        
        .card {
            background: var(--card-bg);
            backdrop-filter: blur(16px);
            border: 1px solid var(--border-color);
            border-radius: 20px;
            padding: 32px;
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4);
            margin-bottom: 25px;
        }
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 25px;
        }
        .form-group label {
            display: block;
            font-size: 0.9rem;
            font-weight: 500;
            margin-bottom: 8px;
            color: #cbd5e1;
        }
        .form-group input {
            width: 100%;
            padding: 12px 16px;
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 12px;
            color: white;
            font-size: 1rem;
            transition: all 0.2s;
        }
        .form-group input:focus {
            outline: none;
            border-color: var(--primary);
            box-shadow: 0 0 0 3px var(--primary-glow);
        }
        .hint { font-size: 0.75rem; color: var(--text-muted); margin-top: 5px; }
        
        button.btn-submit {
            width: 100%;
            padding: 14px;
            background: linear-gradient(135deg, #10b981, #059669);
            border: none;
            border-radius: 12px;
            color: white;
            font-size: 1.05rem;
            font-weight: 600;
            cursor: pointer;
            box-shadow: 0 10px 20px var(--primary-glow);
            transition: all 0.2s;
        }
        button.btn-submit:hover {
            transform: translateY(-2px);
            box-shadow: 0 15px 25px rgba(16, 185, 129, 0.35);
        }
        
        .result-box {
            display: none;
            margin-top: 25px;
            padding: 24px;
            border-radius: 16px;
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid var(--border-color);
        }
        .result-title { font-size: 0.9rem; text-transform: uppercase; letter-spacing: 1px; color: var(--text-muted); }
        .crop-name { font-size: 2.2rem; font-weight: 700; color: #34d399; margin: 8px 0; }
        .alert-error {
            background: rgba(239, 68, 68, 0.15);
            border: 1px solid var(--error-red);
            color: #fca5a5;
            padding: 14px;
            border-radius: 12px;
            margin-top: 15px;
            display: none;
        }
        .alert-warning {
            background: rgba(245, 158, 11, 0.15);
            border: 1px solid var(--warning-amber);
            color: #fcd34d;
            padding: 12px;
            border-radius: 10px;
            margin-top: 12px;
            font-size: 0.9rem;
        }
        .meta-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
            margin-top: 15px;
            padding-top: 15px;
            border-top: 1px solid rgba(255,255,255,0.1);
        }
        .meta-item { font-size: 0.9rem; color: #cbd5e1; }
        .meta-item strong { color: white; }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <div class="badge">NASA POWER Agro-Climatic Intelligence</div>
            <h1>Smart Crop Recommendation System</h1>
            <p class="subtitle">Tailored for Chhatrapati Sambhajinagar District, Maharashtra</p>
        </header>

        <div class="card">
            <form id="cropForm">
                <div class="form-grid">
                    <div class="form-group">
                        <label for="temp">Average Temperature (°C)</label>
                        <input type="text" id="temp" name="temp" placeholder="e.g. 27.2" required>
                        <div class="hint">Trained range: 15.0°C – 36.0°C</div>
                    </div>
                    <div class="form-group">
                        <label for="precip">Annual Precipitation (mm)</label>
                        <input type="text" id="precip" name="precip" placeholder="e.g. 740.0" required>
                        <div class="hint">Trained range: 150 – 1600 mm</div>
                    </div>
                    <div class="form-group">
                        <label for="humidity">Average Humidity (%)</label>
                        <input type="text" id="humidity" name="humidity" placeholder="e.g. 54.0" required>
                        <div class="hint">Trained range: 25% – 85%</div>
                    </div>
                </div>
                <button type="submit" class="btn-submit" id="submitBtn">Get Crop Recommendation</button>
            </form>

            <div id="errorAlert" class="alert-error"></div>

            <div id="resultBox" class="result-box">
                <div class="result-title">Optimal Recommended Crop</div>
                <div class="crop-name" id="cropName">-</div>
                <div id="confidenceText" style="color: #94a3b8; font-size: 0.95rem;">-</div>
                <div id="warningBox" class="alert-warning" style="display: none;"></div>
                
                <div class="meta-grid">
                    <div class="meta-item">Season: <strong id="cropSeason">-</strong></div>
                    <div class="meta-item">Crop Type: <strong id="cropType">-</strong></div>
                    <div class="meta-item">Preferred Soil: <strong id="cropSoil">-</strong></div>
                    <div class="meta-item">District: <strong>Chhatrapati Sambhajinagar</strong></div>
                </div>
                <div style="margin-top: 15px; font-size: 0.9rem; color: #94a3b8; line-height: 1.5;" id="cropDesc"></div>
            </div>
        </div>
    </div>

    <script>
        document.getElementById('cropForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const errAlert = document.getElementById('errorAlert');
            const resBox = document.getElementById('resultBox');
            const warnBox = document.getElementById('warningBox');
            
            errAlert.style.display = 'none';
            resBox.style.display = 'none';
            warnBox.style.display = 'none';

            const payload = {
                temp: document.getElementById('temp').value,
                precip: document.getElementById('precip').value,
                humidity: document.getElementById('humidity').value
            };

            try {
                const res = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const data = await res.json();

                if (!res.ok) {
                    errAlert.textContent = data.error || 'Prediction request rejected.';
                    errAlert.style.display = 'block';
                    return;
                }

                document.getElementById('cropName').textContent = data.recommended_crop;
                document.getElementById('confidenceText').textContent = 'Model Confidence: ' + data.confidence_percent + '%';
                document.getElementById('cropSeason').textContent = data.crop_season;
                document.getElementById('cropType').textContent = data.crop_type;
                document.getElementById('cropSoil').textContent = data.recommended_soil;
                document.getElementById('cropDesc').textContent = data.agronomic_advisory;

                if (data.warning) {
                    warnBox.textContent = data.warning;
                    warnBox.style.display = 'block';
                }

                resBox.style.display = 'block';
            } catch (err) {
                errAlert.textContent = 'Network or connection error communicating with server.';
                errAlert.style.display = 'block';
            }
        });
    </script>
</body>
</html>
"""

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    try:
        app.run(debug=True, host='0.0.0.0', port=port)
    except OSError:
        app.run(debug=True, host='0.0.0.0', port=5005)
