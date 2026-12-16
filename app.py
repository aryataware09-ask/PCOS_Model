import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

try:
    import tensorflow as tf
    import keras
except ImportError:
    pass

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

model = None
load_error = None

if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
    except Exception as e:
        load_error = f"Failed to load model.pkl: {str(e)}"
else:
    load_error = f"Model file not found at: {MODEL_PATH}"

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Neural Intelligence Prediction Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Poppins', sans-serif;
        }
        body {
            background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #4c1d95 100%);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
            color: #f8fafc;
        }
        .dashboard-card {
            background: rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 24px;
            padding: 40px;
            width: 100%;
            max-width: 620px;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
        }
        .badge {
            display: inline-block;
            background: linear-gradient(90deg, #ec4899, #8b5cf6);
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.5px;
            margin-bottom: 12px;
            text-transform: uppercase;
        }
        h1 {
            font-size: 1.85rem;
            font-weight: 700;
            margin-bottom: 8px;
            background: linear-gradient(to right, #ffffff, #c4b5fd);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .subtitle {
            font-size: 0.92rem;
            color: #cbd5e1;
            margin-bottom: 28px;
        }
        .grid-inputs {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 16px;
            margin-bottom: 24px;
        }
        .input-group {
            display: flex;
            flex-direction: column;
        }
        .input-group.full-width {
            grid-column: span 2;
        }
        label {
            font-size: 0.85rem;
            font-weight: 600;
            color: #e2e8f0;
            margin-bottom: 6px;
        }
        input[type="number"] {
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid rgba(148, 163, 184, 0.3);
            border-radius: 12px;
            padding: 12px 14px;
            color: #ffffff;
            font-size: 1rem;
            transition: all 0.2s ease;
        }
        input[type="number"]:focus {
            outline: none;
            border-color: #a855f7;
            box-shadow: 0 0 0 3px rgba(168, 85, 247, 0.3);
        }
        .btn-predict {
            width: 100%;
            padding: 14px;
            border: none;
            border-radius: 14px;
            background: linear-gradient(90deg, #ec4899, #8b5cf6, #6366f1);
            color: white;
            font-size: 1.05rem;
            font-weight: 600;
            cursor: pointer;
            box-shadow: 0 10px 20px -5px rgba(236, 72, 153, 0.5);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .btn-predict:hover {
            transform: translateY(-2px);
            box-shadow: 0 15px 25px -5px rgba(236, 72, 153, 0.65);
        }
        .result-box {
            margin-top: 28px;
            padding: 22px;
            border-radius: 16px;
            background: rgba(15, 23, 42, 0.75);
            border-left: 5px solid #10b981;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.3);
        }
        .result-box.class-zero {
            border-left-color: #f59e0b;
        }
        .notice-box {
            margin-bottom: 20px;
            padding: 14px 16px;
            border-radius: 12px;
            background: rgba(245, 158, 11, 0.15);
            border: 1px solid rgba(245, 158, 11, 0.5);
            color: #fde68a;
            font-size: 0.88rem;
        }
        .metrics {
            display: flex;
            justify-content: space-between;
            margin-top: 12px;
            padding-top: 12px;
            border-top: 1px solid rgba(255, 255, 255, 0.1);
            font-size: 0.9rem;
            color: #cbd5e1;
        }
        .highlight {
            font-size: 1.35rem;
            font-weight: 700;
            color: #34d399;
        }
        .class-zero .highlight {
            color: #fbbf24;
        }
    </style>
</head>
<body>
    <div class="dashboard-card">
        <span class="badge">Keras Sequential Engine • 5-Feature Input</span>
        <h1>Neural Intelligence Prediction Dashboard</h1>
        <p class="subtitle">Enter the 5 numerical feature values below to generate real-time binary classification insights.</p>

        {% if notice_message %}
        <div class="notice-box">
            {{ notice_message }}
        </div>
        {% endif %}

        <form method="POST">
            <div class="grid-inputs">
                <div class="input-group">
                    <label for="f1">Feature 1</label>
                    <input type="number" step="any" id="f1" name="f1" value="{{ features[0] if features else '' }}" placeholder="e.g., 0.5" required>
                </div>
                <div class="input-group">
                    <label for="f2">Feature 2</label>
                    <input type="number" step="any" id="f2" name="f2" value="{{ features[1] if features else '' }}" placeholder="e.g., 1.2" required>
                </div>
                <div class="input-group">
                    <label for="f3">Feature 3</label>
                    <input type="number" step="any" id="f3" name="f3" value="{{ features[2] if features else '' }}" placeholder="e.g., -0.4" required>
                </div>
                <div class="input-group">
                    <label for="f4">Feature 4</label>
                    <input type="number" step="any" id="f4" name="f4" value="{{ features[3] if features else '' }}" placeholder="e.g., 2.1" required>
                </div>
                <div class="input-group full-width">
                    <label for="f5">Feature 5</label>
                    <input type="number" step="any" id="f5" name="f5" value="{{ features[4] if features else '' }}" placeholder="e.g., 0.8" required>
                </div>
            </div>
            <button type="submit" class="btn-predict">Generate Neural Prediction</button>
        </form>

        {% if prediction is not none %}
        <div class="result-box {% if predicted_class == 0 %}class-zero{% endif %}">
            <div>Predicted Output: <span class="highlight">Class {{ predicted_class }} ({{ label_text }})</span></div>
            <div class="metrics">
                <span>Sigmoid Probability: <strong>{{ probability }}%</strong></span>
                <span>Raw Score: <strong>{{ raw_score }}</strong></span>
            </div>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    predicted_class = None
    label_text = ""
    probability = None
    raw_score = None
    features = None
    notice_message = load_error

    if request.method == "POST":
        try:
            f1 = float(request.form["f1"])
            f2 = float(request.form["f2"])
            f3 = float(request.form["f3"])
            f4 = float(request.form["f4"])
            f5 = float(request.form["f5"])
            features = [f1, f2, f3, f4, f5]

            if model is not None:
                input_array = np.array([features], dtype=np.float32)
                raw_pred = model.predict(input_array, verbose=0)
                score = float(raw_pred[0][0])

                predicted_class = 1 if score >= 0.5 else 0
                label_text = "Positive" if predicted_class == 1 else "Negative"
                probability = round(score * 100, 2)
                raw_score = round(score, 6)
                prediction = True
                notice_message = None
            else:
                notice_message = f"Model not loaded ({MODEL_PATH}). Place model.pkl beside app.py to run live inference."

        except Exception as e:
            notice_message = f"Unable to compute prediction: {str(e)}"

    return render_template_string(
        HTML_TEMPLATE,
        notice_message=notice_message,
        prediction=prediction,
        predicted_class=predicted_class,
        label_text=label_text,
        probability=probability,
        raw_score=raw_score,
        features=features
    )

if __name__ == "__main__":
    app.run(debug=True)
