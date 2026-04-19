"""
Diabetes Prediction — Step 2: Deploy (Flask API)
=================================================
Run: python diabetes_app.py
Open: http://localhost:5000
"""

from flask import Flask, request, jsonify
import pickle
import numpy as np
import os
import subprocess
import sys

app = Flask(__name__)

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, 'diabetes_model.pkl')
SCALER_PATH  = os.path.join(BASE_DIR, 'diabetes_scaler.pkl')

if not os.path.exists(MODEL_PATH):
    print("Model not found — training now...")
    subprocess.run([sys.executable, os.path.join(BASE_DIR, 'diabetes_build.py')], check=True)

with open(MODEL_PATH,  'rb') as f: model  = pickle.load(f)
with open(SCALER_PATH, 'rb') as f: scaler = pickle.load(f)
print("Model loaded!")

def predict_diabetes(data):
    features = np.array([[
        float(data['pregnancies']),
        float(data['glucose']),
        float(data['blood_pressure']),
        float(data['skin_thickness']),
        float(data['insulin']),
        float(data['bmi']),
        float(data['dpf']),
        float(data['age'])
    ]])
    scaled = scaler.transform(features)
    pred   = model.predict(scaled)[0]
    proba  = model.predict_proba(scaled)[0]
    return int(pred), float(proba[0]), float(proba[1])

@app.route('/')
def home():
    return HTML, 200, {'Content-Type': 'text/html'}

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No data provided'}), 400
    try:
        pred, prob_no, prob_yes = predict_diabetes(data)
        risk = 'High' if prob_yes >= 0.7 else 'Medium' if prob_yes >= 0.4 else 'Low'
        return jsonify({
            'prediction' : pred,
            'result'     : 'Diabetic' if pred == 1 else 'Not Diabetic',
            'probability': round(prob_yes * 100, 1),
            'risk_level' : risk,
            'prob_no'    : round(prob_no * 100, 1),
            'prob_yes'   : round(prob_yes * 100, 1),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/health')
def health():
    return jsonify({'status': 'ok'})

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Diabetes Predictor</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#f8f8f5;min-height:100vh;padding:2rem;color:#1a1a1a}
.wrap{max-width:680px;margin:0 auto}
h1{font-size:24px;font-weight:600;margin-bottom:4px}
.sub{font-size:14px;color:#666;margin-bottom:2rem}
.card{background:#fff;border:1px solid #e5e5e0;border-radius:14px;padding:1.5rem;margin-bottom:1rem}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
@media(max-width:500px){.grid{grid-template-columns:1fr}}
label{font-size:12px;color:#555;display:block;margin-bottom:5px;font-weight:500}
input{width:100%;padding:10px 12px;border:1px solid #ddd;border-radius:8px;font-size:14px;color:#1a1a1a;outline:none;background:#fafaf8;transition:border .2s}
input:focus{border-color:#7c3aed}
.hint{font-size:11px;color:#aaa;margin-top:3px;margin-bottom:4px}
.presets{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:1.2rem}
.preset{font-size:12px;padding:5px 14px;border:1px solid #ddd;border-radius:20px;background:#fafaf8;cursor:pointer;color:#555;transition:all .15s}
.preset:hover{background:#f3e8ff;border-color:#c084fc;color:#7c3aed}
.btn{width:100%;padding:13px;background:#7c3aed;color:#fff;border:none;border-radius:10px;font-size:15px;font-weight:500;cursor:pointer;margin-top:.5rem;transition:background .2s}
.btn:hover{background:#6d28d9}
.btn:disabled{background:#ccc;cursor:not-allowed}
.loading{text-align:center;color:#888;font-size:14px;padding:1rem;display:none}
.error{color:#dc2626;font-size:13px;padding:.75rem;background:#fef2f2;border:1px solid #fecaca;border-radius:8px;margin-top:1rem;display:none}
.result{margin-top:1.5rem;border-radius:12px;padding:1.5rem;display:none}
.result.positive{background:#fff1f2;border:1px solid #fecdd3}
.result.negative{background:#f0fdf4;border:1px solid #bbf7d0}
.result.medium{background:#fffbeb;border:1px solid #fde68a}
.result-header{display:flex;align-items:center;gap:12px;margin-bottom:1rem}
.result-icon{width:48px;height:48px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:22px;flex-shrink:0}
.result.positive .result-icon{background:#fecdd3}
.result.negative .result-icon{background:#bbf7d0}
.result.medium .result-icon{background:#fde68a}
.result-title{font-size:20px;font-weight:700}
.result.positive .result-title{color:#be123c}
.result.negative .result-title{color:#15803d}
.result.medium .result-title{color:#92400e}
.result-sub{font-size:13px;color:#666;margin-top:2px}
.prob-section{margin-bottom:1rem}
.prob-label{font-size:12px;color:#666;display:flex;justify-content:space-between;margin-bottom:4px}
.prob-track{height:10px;background:#e5e7eb;border-radius:99px;overflow:hidden}
.prob-fill{height:100%;border-radius:99px;transition:width .7s ease}
.fill-yes{background:#f43f5e}
.fill-no{background:#22c55e}
.factors{margin-top:1rem;border-top:1px solid #e5e7eb;padding-top:1rem}
.factor-title{font-size:12px;color:#888;text-transform:uppercase;letter-spacing:.04em;margin-bottom:8px}
.factor-row{display:flex;justify-content:space-between;font-size:13px;padding:4px 0;border-bottom:1px solid #f3f4f6}
.factor-name{color:#555}
.factor-val{font-weight:500;color:#1a1a1a}
.disclaimer{font-size:11px;color:#aaa;margin-top:1rem;line-height:1.6;padding:.75rem;background:#f9fafb;border-radius:8px}
</style>
</head>
<body>
<div class="wrap">
  <h1>Diabetes Risk Predictor</h1>
  <p class="sub">Random Forest · Pima Indians Dataset · For educational purposes only</p>

  <div class="card">
    <div class="presets">
      <span style="font-size:12px;color:#999;align-self:center">Try:</span>
      <button class="preset" onclick="loadPreset('high')">High risk</button>
      <button class="preset" onclick="loadPreset('low')">Low risk</button>
      <button class="preset" onclick="loadPreset('medium')">Medium risk</button>
    </div>

    <div class="grid">
      <div>
        <label>Pregnancies</label>
        <input type="number" id="pregnancies" value="3" min="0" max="20" step="1"/>
        <div class="hint">Number of times pregnant</div>
      </div>
      <div>
        <label>Glucose (mg/dL)</label>
        <input type="number" id="glucose" value="120" min="50" max="250" step="1"/>
        <div class="hint">Normal: 70–100 mg/dL</div>
      </div>
      <div>
        <label>Blood pressure (mm Hg)</label>
        <input type="number" id="blood_pressure" value="70" min="30" max="130" step="1"/>
        <div class="hint">Diastolic. Normal: 60–80</div>
      </div>
      <div>
        <label>Skin thickness (mm)</label>
        <input type="number" id="skin_thickness" value="23" min="5" max="100" step="1"/>
        <div class="hint">Triceps fold. Normal: 10–40</div>
      </div>
      <div>
        <label>Insulin (mu U/ml)</label>
        <input type="number" id="insulin" value="80" min="0" max="900" step="1"/>
        <div class="hint">2-hour serum. Normal: 16–166</div>
      </div>
      <div>
        <label>BMI</label>
        <input type="number" id="bmi" value="25" min="10" max="70" step="0.1"/>
        <div class="hint">Normal: 18.5–24.9</div>
      </div>
      <div>
        <label>Diabetes pedigree</label>
        <input type="number" id="dpf" value="0.4" min="0.05" max="2.5" step="0.01"/>
        <div class="hint">Family history score</div>
      </div>
      <div>
        <label>Age (years)</label>
        <input type="number" id="age" value="33" min="18" max="90" step="1"/>
      </div>
    </div>

    <button class="btn" onclick="predict()">Predict diabetes risk</button>
    <div class="loading" id="loading">Analysing...</div>
    <div class="error" id="error"></div>

    <div class="result" id="result">
      <div class="result-header">
        <div class="result-icon" id="result-icon"></div>
        <div>
          <div class="result-title" id="result-title"></div>
          <div class="result-sub" id="result-sub"></div>
        </div>
      </div>

      <div class="prob-section">
        <div class="prob-label">
          <span>Diabetes probability</span>
          <span id="prob-yes-label"></span>
        </div>
        <div class="prob-track">
          <div class="prob-fill fill-yes" id="prob-yes-bar" style="width:0%"></div>
        </div>
      </div>

      <div class="prob-section">
        <div class="prob-label">
          <span>No diabetes probability</span>
          <span id="prob-no-label"></span>
        </div>
        <div class="prob-track">
          <div class="prob-fill fill-no" id="prob-no-bar" style="width:0%"></div>
        </div>
      </div>

      <div class="factors">
        <div class="factor-title">Input summary</div>
        <div id="factor-list"></div>
      </div>

      <div class="disclaimer">
        This tool is for educational purposes only and is not a medical diagnosis.
        Always consult a qualified healthcare professional for medical advice.
      </div>
    </div>
  </div>
</div>

<script>
const presets = {
  high  : {pregnancies:6, glucose:148, blood_pressure:72, skin_thickness:35, insulin:100, bmi:33.6, dpf:0.627, age:50},
  low   : {pregnancies:1, glucose:85,  blood_pressure:66, skin_thickness:29, insulin:80,  bmi:26.6, dpf:0.351, age:31},
  medium: {pregnancies:3, glucose:120, blood_pressure:70, skin_thickness:23, insulin:80,  bmi:30.0, dpf:0.450, age:40},
};

function loadPreset(key) {
  const p = presets[key];
  Object.keys(p).forEach(k => document.getElementById(k).value = p[k]);
  document.getElementById('result').style.display = 'none';
  document.getElementById('error').style.display  = 'none';
}

async function predict() {
  const fields = ['pregnancies','glucose','blood_pressure','skin_thickness','insulin','bmi','dpf','age'];
  const data = {};
  for (const f of fields) {
    const v = parseFloat(document.getElementById(f).value);
    if (isNaN(v)) { showError('Please fill in all fields.'); return; }
    data[f] = v;
  }

  document.getElementById('loading').style.display = 'block';
  document.getElementById('result').style.display  = 'none';
  document.getElementById('error').style.display   = 'none';
  document.querySelector('.btn').disabled = true;

  try {
    const r = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(data)
    });
    const d = await r.json();
    if (!r.ok) { showError(d.error); return; }
    showResult(d, data);
  } catch(e) {
    showError('Could not connect to server.');
  } finally {
    document.getElementById('loading').style.display = 'none';
    document.querySelector('.btn').disabled = false;
  }
}

function showResult(d, inputs) {
  const box      = document.getElementById('result');
  const isPos    = d.prediction === 1;
  const isMedium = !isPos && d.prob_yes >= 30;

  box.className = 'result ' + (isPos ? 'positive' : isMedium ? 'medium' : 'negative');
  document.getElementById('result-icon').textContent = isPos ? '!' : isMedium ? '~' : 'v';
  document.getElementById('result-title').textContent = d.result;
  document.getElementById('result-sub').textContent =
    'Risk level: ' + d.risk_level + ' · Confidence: ' + d.probability + '%';

  document.getElementById('prob-yes-label').textContent = d.prob_yes + '%';
  document.getElementById('prob-no-label').textContent  = d.prob_no  + '%';
  document.getElementById('prob-yes-bar').style.width   = d.prob_yes + '%';
  document.getElementById('prob-no-bar').style.width    = d.prob_no  + '%';

  const labels = {
    pregnancies:'Pregnancies', glucose:'Glucose', blood_pressure:'Blood pressure',
    skin_thickness:'Skin thickness', insulin:'Insulin', bmi:'BMI',
    dpf:'Diabetes pedigree', age:'Age'
  };
  document.getElementById('factor-list').innerHTML = Object.entries(inputs).map(([k,v]) =>
    `<div class="factor-row"><span class="factor-name">${labels[k]}</span><span class="factor-val">${v}</span></div>`
  ).join('');

  box.style.display = 'block';
}

function showError(msg) {
  const el = document.getElementById('error');
  el.textContent = msg;
  el.style.display = 'block';
}
</script>
</body>
</html>"""

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting Diabetes Predictor at http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
