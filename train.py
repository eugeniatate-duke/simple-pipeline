# train.py
"""
Simple ML pipeline for Iris classification.

Author: Eugenia Tate for AIPI510 
Date: 11/11/2025

Run from project root: python train.py
Outputs:
 - results/test_accuracy.txt
 - model/logreg_iris.pkl
"""
import pathlib
import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import datetime

# ---------------------------- CITED BLOCK -----------------------------------------
# Used help of ChatGPT (OpenAI GPT-5) on 11/10/2025 to structure this train.py script.
# -how to load the Iris dataset (X, y splits)
# - how to train/test splitting, preprocessing, model fitting
# All code execution, validation, and interpretation were done by the author.

# Reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Paths
ROOT = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "model"
RESULTS_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# 1) Load data
data = load_iris(as_frame=True)
X = data.data
y = data.target

# 2) Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)

# 3) Preprocess (fit on train only)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 4) Model (simple, fast)
model = LogisticRegression(random_state=RANDOM_SEED, max_iter=200)
model.fit(X_train_s, y_train)

# 5) Evaluate
y_pred = model.predict(X_test_s)
acc = accuracy_score(y_test, y_pred)

# 6) Save results & artifacts
# Save model + scaler
joblib.dump({"model": model, "scaler": scaler}, MODEL_DIR / "logreg_iris.pkl")

# ------------------------------ END OF CITED BLOCK --------------------------------

# Save results to JSON
results = {
    "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
    "dataset": "iris (sklearn)",
    "model": "LogisticRegression",
    "random_seed": RANDOM_SEED,
    "test_size": 0.2,
    "test_accuracy": float(acc)
}
with open(RESULTS_DIR / "results.json", "w") as f:
    json.dump(results, f, indent=2)

# Save to a regulat .txt file
with open(RESULTS_DIR / "test_accuracy.txt", "w") as f:
    f.write(f"test_accuracy={acc:.4f}\n")

# Print to console 
print("=== TRAINING COMPLETE ===")
print(f"Test accuracy: {acc:.4f}")
print(f"Results written to: {RESULTS_DIR / 'results.json'}")
print(f"Model written to: {MODEL_DIR / 'logreg_iris.pkl'}")