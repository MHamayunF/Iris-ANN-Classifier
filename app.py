"""
Flask ANN - Iris Flower Classifier
Run: python app.py
"""

import os, pickle, traceback
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ── Load model artifacts once at startup ──────────────────────────────────────
MODEL   = None
SCALER  = None
ENCODER = None
HISTORY = None
LOAD_ERROR = None

def load_artifacts():
    global MODEL, SCALER, ENCODER, HISTORY, LOAD_ERROR
    try:
        import tensorflow as tf
        MODEL   = tf.keras.models.load_model('model/iris_ann_model.h5')
        with open('model/scaler.pkl',  'rb') as f: SCALER  = pickle.load(f)
        with open('model/encoder.pkl', 'rb') as f: ENCODER = pickle.load(f)
        with open('model/history.pkl', 'rb') as f: HISTORY = pickle.load(f)
        print("✅ All model artifacts loaded successfully.")
    except Exception as e:
        LOAD_ERROR = str(e)
        traceback.print_exc()
        print(f"❌ Failed to load model: {e}")
        print("   Run  python train_model.py  first to generate model files.")

load_artifacts()

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html',
                           model_loaded=(MODEL is not None),
                           load_error=LOAD_ERROR)

@app.route('/predict', methods=['POST'])
def predict():
    if MODEL is None:
        return jsonify({'success': False,
                        'error': f'Model not loaded. {LOAD_ERROR}'}), 503
    try:
        data = request.get_json()
        features = [
            float(data['sepal_length']),
            float(data['sepal_width']),
            float(data['petal_length']),
            float(data['petal_width']),
        ]

        # Validate ranges
        ranges = {'sepal_length': (4.0, 8.0), 'sepal_width': (2.0, 5.0),
                  'petal_length': (1.0, 7.0), 'petal_width': (0.1, 3.0)}
        keys   = list(ranges.keys())
        for i, key in enumerate(keys):
            lo, hi = ranges[key]
            if not (lo <= features[i] <= hi):
                return jsonify({'success': False,
                                'error': f'{key.replace("_", " ").title()} should be between {lo} and {hi} cm'}), 400

        arr     = np.array([features])
        scaled  = SCALER.transform(arr)
        probs   = MODEL.predict(scaled, verbose=0)[0]           # shape (3,)
        pred_idx = int(np.argmax(probs))
        species  = ENCODER.classes_[pred_idx]
        confidence = float(probs[pred_idx]) * 100

        all_probs = {cls: round(float(p) * 100, 2)
                     for cls, p in zip(ENCODER.classes_, probs)}

        return jsonify({
            'success':    True,
            'species':    species,
            'confidence': round(confidence, 2),
            'all_probs':  all_probs,
            'features':   dict(zip(keys, features))
        })

    except (KeyError, ValueError) as e:
        return jsonify({'success': False, 'error': f'Invalid input: {e}'}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/stats')
def stats():
    """Return model training stats for the dashboard."""
    if HISTORY is None:
        return jsonify({'success': False, 'error': 'History not available'}), 503
    return jsonify({'success': True, 'history': HISTORY})


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000)
