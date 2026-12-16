import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

# Load the pickled Keras Sequential model
MODEL_PATH = os.environ.get("MODEL_PATH", "model.pkl")


def load_model(path):
    if not os.path.exists(path):
        pkl_files = [f for f in os.listdir(".") if f.endswith(".pkl")]
        if pkl_files:
            path = pkl_files[0]
        else:
            raise FileNotFoundError(f"Model file '{path}' not found in directory.")
    with open(path, "rb") as f:
        return pickle.load(f)


try:
    model = load_model(MODEL_PATH)
    model_error = None
except Exception as e:
    model = None
    model_error = str(e)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Neural Network Prediction Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-gradient: linear-gradient(135deg, #fdfbfb 0%, #f3e7e9 35%, #e3eeff 70%, #e0f7fa 100%);
            --card-bg: rgba(255, 255, 255, 0.88);
            --primary: #6366f1;
            --secondary: #ec4899;
            --text-main: #1e293b;
            --text-muted: #64748b;
            --border-light: rgba(226, 232, 240, 0.9);
            --shadow-soft: 0 20px 40px -15px rgba(99, 102, 241, 0.15), 0 8px 20px -8px rgba(0, 0, 0, 0.05);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        body {
            min-height: 100vh;
            background: var(--bg-gradient);
            color: var(--text-main);
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 2rem 1rem;
            position: relative;
            overflow-x: hidden;
        }

        .decor-blob-top-left {
            position: fixed;
            top: -60px;
            left: -60px;
            width: 340px;
            height: 340px;
            z-index: 0;
            pointer-events: none;
            opacity: 0.75;
        }

        .decor-blob-bottom-right {
            position: fixed;
            bottom: -70px;
            right: -50px;
            width: 380px;
            height: 380px;
            z-index: 0;
            pointer-events: none;
            opacity: 0.75;
        }

        .decor-floating-card-left {
            position: fixed;
            top: 18%;
            left: 4%;
            width: 150px;
            z-index: 0;
            pointer-events: none;
            opacity: 0.85;
            animation: floatSlow 6s ease-in-out infinite;
        }

        .decor-floating-card-right {
            position: fixed;
            bottom: 18%;
            right: 4%;
            width: 160px;
            z-index: 0;
            pointer-events: none;
            opacity: 0.85;
            animation: floatSlow 7s ease-in-out infinite reverse;
        }

        @keyframes floatSlow {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-14px); }
        }

        .dashboard-container {
            position: relative;
            z-index: 1;
            width: 100%;
            max-width: 960px;
            background: var(--card-bg);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid #ffffff;
            border-radius: 28px;
            box-shadow: var(--shadow-soft);
            padding: 2.5rem;
        }

        .header {
            text-align: center;
            margin-bottom: 2.25rem;
        }

        .badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: linear-gradient(90deg, #eef2ff, #fce7f3);
            color: #4f46e5;
            font-size: 0.8rem;
            font-weight: 700;
            padding: 6px 14px;
            border-radius: 999px;
            border: 1px solid #e0e7ff;
            margin-bottom: 0.75rem;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }

        .header h1 {
            font-size: 1.9rem;
            font-weight: 700;
            background: linear-gradient(135deg, #312e81 0%, #6366f1 50%, #db2777 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }

        .header p {
            color: var(--text-muted);
            font-size: 0.95rem;
        }

        .grid-layout {
            display: grid;
            grid-template-columns: 1.15fr 0.85fr;
            gap: 2rem;
            align-items: stretch;
        }

        @media (max-width: 780px) {
            .grid-layout {
                grid-template-columns: 1fr;
            }
            .decor-floating-card-left, .decor-floating-card-right {
                display: none;
            }
        }

        .panel {
            background: #ffffff;
            border-radius: 20px;
            padding: 1.75rem;
            border: 1px solid var(--border-light);
            box-shadow: 0 4px 20px rgba(148, 163, 184, 0.08);
        }

        .panel-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--text-main);
            margin-bottom: 1.25rem;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .input-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1rem;
        }

        .input-group {
            display: flex;
            flex-direction: column;
        }

        .input-group.full-width {
            grid-column: span 2;
        }

        label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #475569;
            margin-bottom: 0.4rem;
        }

        input[type="number"] {
            width: 100%;
            padding: 0.75rem 1rem;
            border-radius: 12px;
            border: 1.5px solid #e2e8f0;
            background: #f8fafc;
            font-size: 0.95rem;
            color: var(--text-main);
            transition: all 0.2s ease;
        }

        input[type="number"]:focus {
            outline: none;
            border-color: var(--primary);
            background: #ffffff;
            box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.12);
        }

        .btn-submit {
            margin-top: 1.5rem;
            width: 100%;
            padding: 0.9rem 1.5rem;
            border: none;
            border-radius: 14px;
            background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
            color: #ffffff;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            box-shadow: 0 10px 20px -6px rgba(99, 102, 241, 0.45);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }

        .btn-submit:hover {
            transform: translateY(-2px);
            box-shadow: 0 14px 24px -6px rgba(99, 102, 241, 0.55);
        }

        .output-panel {
            background: linear-gradient(160deg, #fafaff 0%, #fdf2f8 55%, #f0fdf4 100%);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            position: relative;
            overflow: hidden;
        }

        .output-visual-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .result-card {
            background: rgba(255, 255, 255, 0.92);
            border-radius: 18px;
            padding: 1.5rem;
            text-align: center;
            border: 1px solid #f1f5f9;
            box-shadow: 0 10px 25px -10px rgba(99, 102, 241, 0.15);
            margin: 1.25rem 0;
            position: relative;
            z-index: 2;
        }

        .result-label {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-muted);
            font-weight: 700;
        }

        .result-class {
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0.4rem 0;
            color: #1e293b;
        }

        .class-positive {
            color: #059669;
        }

        .class-negative {
            color: #6366f1;
        }

        .prob-pill {
            display: inline-block;
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.88rem;
            font-weight: 600;
            background: #eef2ff;
            color: #4f46e5;
            margin-top: 0.4rem;
        }

        .progress-track {
            width: 100%;
            height: 10px;
            background: #e2e8f0;
            border-radius: 999px;
            overflow: hidden;
            margin-top: 1rem;
        }

        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #818cf8, #f472b6, #34d399);
            border-radius: 999px;
            transition: width 0.5s ease;
        }

        .placeholder-box {
            text-align: center;
            padding: 1.5rem 1rem;
            color: var(--text-muted);
        }

        .error-banner {
            background: #fef2f2;
            border: 1px solid #fecaca;
            color: #b91c1c;
            padding: 0.9rem 1rem;
            border-radius: 12px;
            font-size: 0.88rem;
            margin-bottom: 1rem;
        }

        .model-meta {
            display: flex;
            justify-content: space-around;
            background: rgba(255, 255, 255, 0.7);
            border-radius: 12px;
            padding: 0.75rem;
            font-size: 0.78rem;
            color: #475569;
            border: 1px solid #e2e8f0;
        }

        .model-meta span strong {
            color: #1e293b;
        }
    </style>
</head>
<body>

    <svg class="decor-blob-top-left" viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg">
        <path fill="#E0E7FF" d="M44.7,-76.4C58.8,-69.2,71.8,-59.1,79.6,-45.8C87.4,-32.6,90,-16.3,88.5,-0.9C87,14.6,81.4,29.2,73.1,42.2C64.8,55.2,53.8,66.6,40.5,73.8C27.2,81,13.6,84,-0.8,85.4C-15.2,86.8,-30.4,86.6,-43.9,79.8C-57.4,73,-69.2,59.6,-77.1,44.4C-85,29.2,-89,14.6,-88.2,0.5C-87.4,-13.7,-81.8,-27.4,-73.2,-39.3C-64.6,-51.2,-53,-61.3,-39.8,-68.9C-26.6,-76.5,-13.3,-81.6,1.1,-83.5C15.5,-85.4,30.6,-83.6,44.7,-76.4Z" transform="translate(100 100)" />
    </svg>

    <svg class="decor-blob-bottom-right" viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg">
        <path fill="#FCE7F3" d="M39.9,-68.1C52.1,-61.5,62.7,-51.4,70.5,-39.2C78.3,-27,83.3,-13.5,83.1,-0.1C82.9,13.3,77.5,26.6,69.6,38.4C61.7,50.2,51.3,60.5,39.1,67.6C26.9,74.7,13.5,78.6,-0.5,79.5C-14.5,80.4,-29,78.3,-41.6,71.4C-54.2,64.5,-64.9,52.8,-72.2,39.4C-79.5,26,-83.4,13,-82.8,0.3C-82.2,-12.3,-77.1,-24.6,-69.4,-35.3C-61.7,-46,-51.4,-55.1,-39.6,-62C-27.8,-68.9,-13.9,-73.6,0.1,-73.8C14.1,-74,27.7,-74.7,39.9,-68.1Z" transform="translate(100 100)" />
    </svg>

    <svg class="decor-floating-card-left" viewBox="0 0 180 180" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect x="10" y="20" width="160" height="140" rx="24" fill="#FFFFFF" fill-opacity="0.85" stroke="#E0E7FF" stroke-width="2"/>
        <circle cx="45" cy="52" r="12" fill="#DDD6FE"/>
        <rect x="68" y="45" width="75" height="6" rx="3" fill="#C7D2FE"/>
        <rect x="68" y="56" width="48" height="5" rx="2.5" fill="#E2E8F0"/>
        <rect x="32" y="110" width="16" height="30" rx="6" fill="#A5B4FC"/>
        <rect x="58" y="92" width="16" height="48" rx="6" fill="#F9A8D4"/>
        <rect x="84" y="102" width="16" height="38" rx="6" fill="#6EE7B7"/>
        <rect x="110" y="82" width="16" height="58" rx="6" fill="#93C5FD"/>
        <rect x="136" y="96" width="16" height="44" rx="6" fill="#FCD34D"/>
    </svg>

    <svg class="decor-floating-card-right" viewBox="0 0 180 180" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect x="10" y="20" width="160" height="140" rx="24" fill="#FFFFFF" fill-opacity="0.85" stroke="#FCE7F3" stroke-width="2"/>
        <line x1="48" y1="60" x2="92" y2="90" stroke="#C7D2FE" stroke-width="2.5"/>
        <line x1="48" y1="120" x2="92" y2="90" stroke="#FBCFE8" stroke-width="2.5"/>
        <line x1="92" y1="90" x2="136" y2="68" stroke="#A7F3D0" stroke-width="2.5"/>
        <line x1="92" y1="90" x2="136" y2="115" stroke="#BAE6FD" stroke-width="2.5"/>
        <circle cx="48" cy="60" r="12" fill="#E0E7FF" stroke="#818CF8" stroke-width="2"/>
        <circle cx="48" cy="120" r="12" fill="#FCE7F3" stroke="#F472B6" stroke-width="2"/>
        <circle cx="92" cy="90" r="16" fill="#ECFDF5" stroke="#34D399" stroke-width="2"/>
        <circle cx="136" cy="68" r="11" fill="#EFF6FF" stroke="#60A5FA" stroke-width="2"/>
        <circle cx="136" cy="115" r="11" fill="#FEF3C7" stroke="#FBBF24" stroke-width="2"/>
    </svg>

    <div class="dashboard-container">
        <div class="header">
            <div class="badge">Keras Sequential Engine &bull; 5-Feature Input</div>
            <h1>Neural Intelligence Prediction Dashboard</h1>
            <p>Enter the 5 numerical feature values below to generate real-time binary classification insights.</p>
        </div>

        {% if model_error %}
        <div class="error-banner">
            <strong>Model Loading Notice:</strong> {{ model_error }}. Ensure your <code>.pkl</code> file is placed in the same directory as <code>app.py</code>.
        </div>
        {% endif %}

        {% if input_error %}
        <div class="error-banner">
            <strong>Input Validation Error:</strong> {{ input_error }}
        </div>
        {% endif %}

        <div class="grid-layout">
            <div class="panel">
                <div class="panel-title">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#6366f1" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="4"/><path d="M9 9h6v6H9z"/></svg>
                    Feature Input Parameters
                </div>

                <form method="POST" action="/">
                    <div class="input-grid">
                        <div class="input-group">
                            <label for="f1">Feature 1 (Input 1)</label>
                            <input type="number" step="any" id="f1" name="f1" placeholder="e.g., 0.50" value="{{ values[0] if values else '' }}" required>
                        </div>
                        <div class="input-group">
                            <label for="f2">Feature 2 (Input 2)</label>
                            <input type="number" step="any" id="f2" name="f2" placeholder="e.g., 1.20" value="{{ values[1] if values else '' }}" required>
                        </div>
                        <div class="input-group">
                            <label for="f3">Feature 3 (Input 3)</label>
                            <input type="number" step="any" id="f3" name="f3" placeholder="e.g., -0.35" value="{{ values[2] if values else '' }}" required>
                        </div>
                        <div class="input-group">
                            <label for="f4">Feature 4 (Input 4)</label>
                            <input type="number" step="any" id="f4" name="f4" placeholder="e.g., 0.85" value="{{ values[3] if values else '' }}" required>
                        </div>
                        <div class="input-group full-width">
                            <label for="f5">Feature 5 (Input 5)</label>
                            <input type="number" step="any" id="f5" name="f5" placeholder="e.g., 0.10" value="{{ values[4] if values else '' }}" required>
                        </div>
                    </div>
                    <button type="submit" class="btn-submit">Generate Prediction</button>
                </form>
            </div>

            <div class="panel output-panel">
                <div class="output-visual-header">
                    <div class="panel-title" style="margin-bottom:0;">
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#ec4899" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>
                        Model Output
                    </div>
                    <svg width="36" height="36" viewBox="0 0 40 40" fill="none">
                        <circle cx="20" cy="20" r="18" fill="#FCE7F3"/>
                        <path d="M20 10L22.2 17.8L30 20L22.2 22.2L20 30L17.8 22.2L10 20L17.8 17.8L20 10Z" fill="#F472B6"/>
                    </svg>
                </div>

                {% if prediction is not none %}
                <div class="result-card">
                    <svg width="120" height="36" viewBox="0 0 120 36" fill="none" style="margin-bottom: 0.5rem;">
                        <rect x="10" y="6" width="100" height="24" rx="12" fill="#EEF2FF"/>
                        <circle cx="32" cy="18" r="6" fill="#818CF8"/>
                        <circle cx="60" cy="18" r="6" fill="#F472B6"/>
                        <circle cx="88" cy="18" r="6" fill="#34D399"/>
                    </svg>

                    <div class="result-label">Predicted Classification</div>
                    <div class="result-class {{ 'class-positive' if pred_class == 1 else 'class-negative' }}">
                        Class {{ pred_class }} ({{ 'Positive' if pred_class == 1 else 'Negative' }})
                    </div>
                    <div class="prob-pill">
                        Sigmoid Probability: {{ "%.4f"|format(probability) }} ({{ "%.2f"|format(probability * 100) }}%)
                    </div>

                    <div class="progress-track">
                        <div class="progress-fill" style="width: {{ (probability * 100)|round(1) }}%;"></div>
                    </div>
                </div>
                {% else %}
                <div class="result-card placeholder-box">
                    <svg width="96" height="72" viewBox="0 0 96 72" fill="none" style="margin: 0 auto 0.75rem;">
                        <rect x="12" y="10" width="72" height="52" rx="14" fill="#EEF2FF"/>
                        <circle cx="34" cy="36" r="10" fill="#C7D2FE"/>
                        <circle cx="62" cy="36" r="10" fill="#FBCFE8"/>
                        <path d="M44 36H52" stroke="#818CF8" stroke-width="2.5" stroke-linecap="round"/>
                    </svg>
                    <p style="font-weight: 600; color: #334155; margin-bottom: 4px;">Awaiting Input Values</p>
                    <p style="font-size: 0.84rem;">Fill in all 5 numerical features and click <strong>Generate Prediction</strong>.</p>
                </div>
                {% endif %}

                <div class="model-meta">
                    <span>Architecture: <strong>5 &rarr; 8 &rarr; 10 &rarr; 1</strong></span>
                    <span>Activation: <strong>ReLU / Sigmoid</strong></span>
                </div>
            </div>
        </div>
    </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    pred_class = None
    input_error = None
    values = []

    if request.method == "POST":
        try:
            if model is None:
                raise RuntimeError("Model is not loaded. Check your .pkl file path.")

            raw_values = [
                request.form.get("f1", ""),
                request.form.get("f2", ""),
                request.form.get("f3", ""),
                request.form.get("f4", ""),
                request.form.get("f5", "")
            ]
            values = raw_values
            features = [float(val.strip()) for val in raw_values]

            if any(np.isnan(features)) or any(np.isinf(features)):
                raise ValueError("Inputs must be valid finite numbers.")

            input_array = np.array([features], dtype=np.float32)
            raw_pred = model.predict(input_array, verbose=0)
            probability = float(raw_pred[0][0])
            pred_class = 1 if probability >= 0.5 else 0
            prediction = probability

        except ValueError:
            input_error = "Please enter valid numerical values in all 5 input fields."
        except Exception as e:
            input_error = f"Prediction error: {str(e)}"

    return render_template_string(
        HTML_TEMPLATE,
        prediction=prediction,
        probability=probability,
        pred_class=pred_class,
        values=values,
        model_error=model_error,
        input_error=input_error
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
