# Iris ANN Classifier — Flask Web App

A production-ready Flask app for classifying Iris flowers using an 
Artificial Neural Network built with TensorFlow/Keras.

## Project Structure

```
iris_flask_project/
│
├── app.py               ← Flask server (routes, prediction logic)
├── train_model.py       ← Train ANN & save model artifacts
├── requirements.txt     ← Python dependencies
│
├── model/               ← Auto-created by train_model.py
│   ├── iris_ann_model.h5
│   ├── scaler.pkl
│   ├── encoder.pkl
│   └── history.pkl
│
└── templates/
    └── index.html       ← Full UI (prediction form + charts)
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the Iris dataset
Download `Iris.csv` from Kaggle:
https://www.kaggle.com/datasets/uciml/iris

Place `Iris.csv` in the root of the project folder.

### 3. Train the model
```bash
python train_model.py
```
This will:
- Train the ANN for 100 epochs
- Print test accuracy & classification report
- Save model files to the `model/` folder

### 4. Run the Flask app
```bash
python app.py
```
Open http://127.0.0.1:5000 in your browser.

---

## ANN Architecture

```
Input Layer  →  4 features (sepal/petal length & width)
Dense(16)    →  ReLU activation
Dropout(0.2) →  Regularization
Dense(8)     →  ReLU activation
Dense(3)     →  Softmax (one per class)
```

- **Optimizer**: Adam  
- **Loss**: Categorical Cross-Entropy  
- **Epochs**: 100 · **Batch size**: 8

---

## API Endpoints

| Endpoint   | Method | Description                        |
|------------|--------|------------------------------------|
| `/`        | GET    | Main UI                            |
| `/predict` | POST   | JSON input → species + confidence  |
| `/stats`   | GET    | Training history for charts        |

### POST /predict — Example

**Request:**
```json
{
  "sepal_length": 5.1,
  "sepal_width":  3.5,
  "petal_length": 1.4,
  "petal_width":  0.2
}
```

**Response:**
```json
{
  "success": true,
  "species": "Iris-setosa",
  "confidence": 99.87,
  "all_probs": {
    "Iris-setosa": 99.87,
    "Iris-versicolor": 0.08,
    "Iris-virginica": 0.05
  }
}
```

---

## Classes

| Class              | Encoding |
|--------------------|----------|
| Iris-setosa        | 0        |
| Iris-versicolor    | 1        |
| Iris-virginica     | 2        |
